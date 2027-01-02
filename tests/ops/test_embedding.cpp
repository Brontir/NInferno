#include "core/weight.h"
#include "ninferno/ops/embedding.h"
#include "ninferno/ops/mtp_pack.h"
#include "ninferno/ops/rmsnorm.h"
#include "ops/op_tester.h"
#include "core/device.h"
#include "core/decode_graph.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr std::int32_t kVocab             = 248320;
constexpr std::int32_t kLastFrontendToken = 248076;
constexpr std::int32_t kMaskToken         = 248077; // existing DFlash
constexpr std::int32_t kDFlash2MaskToken  = 248070;
constexpr std::int32_t kQ6D               = 5120;
constexpr std::int32_t kQ8VisionD         = 2048;
constexpr std::int32_t kQ8TextD           = 5120;
constexpr std::int32_t kFp8D              = 5120;
constexpr std::int32_t kDenseRows         = 2304;
constexpr std::int32_t kDenseD            = 1152;
constexpr std::int32_t kQ6Group           = 64;
constexpr std::int32_t kQ8Group           = 32;

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

std::uint16_t f32_to_f16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));

    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::uint32_t mantissa   = bits & 0x007fffffu;
    int exponent             = static_cast<int>((bits >> 23) & 0xffu) - 127;
    if (((bits >> 23) & 0xffu) == 0xffu) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0 ? 0x7c00u : 0x7e00u));
    }
    if (exponent > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exponent >= -14) {
        std::uint32_t half_exponent = static_cast<std::uint32_t>(exponent + 15);
        std::uint32_t rounded       = mantissa + 0x00000fffu + ((mantissa >> 13) & 1u);
        if ((rounded & 0x00800000u) != 0) {
            rounded = 0;
            if (++half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
        return static_cast<std::uint16_t>(sign | (half_exponent << 10) | (rounded >> 13));
    }
    if (exponent < -24) return static_cast<std::uint16_t>(sign);

    mantissa |= 0x00800000u;
    const int shift             = -exponent - 14;
    std::uint32_t half_mantissa = mantissa >> (shift + 13);
    const std::uint32_t rem     = mantissa & ((1u << (shift + 13)) - 1u);
    const std::uint32_t halfway = 1u << (shift + 12);
    if (rem > halfway || (rem == halfway && (half_mantissa & 1u) != 0)) { ++half_mantissa; }
    return static_cast<std::uint16_t>(sign | half_mantissa);
}

float f16_to_f32(std::uint16_t value) {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
    const std::uint32_t exp  = (value >> 10) & 0x1fu;
    std::uint32_t mantissa   = value & 0x03ffu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --unbiased;
            }
            bits = sign | (static_cast<std::uint32_t>(unbiased + 127) << 23) |
                   ((mantissa & 0x03ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

double decode_e4m3fn(std::uint8_t word) {
    const bool negative   = (word & 0x80u) != 0;
    const std::uint32_t e = (word >> 3) & 0x0fu;
    const std::uint32_t m = word & 0x07u;
    if (e == 0x0fu && m == 0x07u) {
        throw std::invalid_argument("embedding test E4M3FN code is NaN");
    }
    const double magnitude =
        e == 0 ? static_cast<double>(m) * std::ldexp(1.0, -9)
               : (1.0 + static_cast<double>(m) / 8.0) * std::ldexp(1.0, static_cast<int>(e) - 7);
    return negative ? -magnitude : magnitude;
}

std::uint16_t load_u16_le(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    if (offset + 2 > bytes.size()) throw std::out_of_range("embedding test scale read");
    return static_cast<std::uint16_t>(bytes[offset]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(bytes[offset + 1]) << 8);
}

void store_u16_le(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint16_t value) {
    bytes[offset]     = static_cast<std::uint8_t>(value);
    bytes[offset + 1] = static_cast<std::uint8_t>(value >> 8);
}

std::vector<std::int32_t> repeated_ids(std::size_t count) {
    constexpr std::int32_t values[] = {
        0, 1, 42, 12345, kLastFrontendToken, kMaskToken, kVocab - 1, 42,
    };
    std::vector<std::int32_t> result(count);
    for (std::size_t i = 0; i < count; ++i) result[i] = values[i % std::size(values)];
    return result;
}

std::vector<std::int32_t> dflash2_ids(std::size_t count, bool masked = false) {
    std::vector<std::int32_t> ids(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (masked)
            ids[i] = i % 16 == 0 && count > 1 ? 12345 : kDFlash2MaskToken;
        else if (i % 31 == 30)
            ids[i] = kLastFrontendToken;
        else if (i % 32 == 31)
            ids[i] = kVocab - 1;
        else
            ids[i] = (static_cast<int>((i + (i / 128) * 17) % 128) * 9973 + 12345) %
                     (kLastFrontendToken + 1);
    }
    return ids;
}

std::vector<std::int32_t> dflash2_fixture_ids() {
    auto ids = dflash2_ids(128);
    for (int i = 0; i < 128; ++i) ids.push_back((i * 9973 + 12345) % (kLastFrontendToken + 1));
    const auto edges = repeated_ids(8);
    ids.insert(ids.end(), edges.begin(), edges.end());
    ids.push_back(kDFlash2MaskToken);
    return ids;
}

template <typename T>
std::vector<T> guarded_to_host(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<T> result(count);
    buffer.copy_to_host(result.data(), count * sizeof(T));
    return result;
}

int verify_input(const char* label, const GuardedDeviceBuffer& ids,
                 const std::vector<std::int32_t>& expected) {
    int failures = ids.verify_guards(label);
    failures += verify_exact(label, guarded_to_host<std::int32_t>(ids, expected.size()), expected);
    return failures;
}

// No reduction or intermediate rounding is needed: represented code * scale is exact in FP32
// for these fixtures. BF16 final RNE has at most 1/256 relative error; 0x3c04 FP16 scale * code 1
// is a legal halfway case whose correct BF16 result exceeds the old 0.0038 bound. Half the
// minimum BF16 subnormal handles underflow. Compare the unrounded FP64 ideal at every element.
constexpr PointwiseCriterion kQuantizedOutputTolerance{
    /*absolute=*/0x1p-134,
    /*relative=*/0x1p-8,
};

int verify_quantized(const char* label, const GuardedDeviceBuffer& output,
                     const std::vector<double>& expected, std::size_t offset = 0) {
    std::vector<std::uint16_t> bits(expected.size());
    output.copy_to_host(bits.data(), bits.size() * 2, offset);
    std::vector<double> actual(bits.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        actual[i] = static_cast<double>(bf16_to_f32(bits[i]));
    }
    return verify_pointwise(label, actual, expected, kQuantizedOutputTolerance);
}

struct Q6Row {
    std::int32_t id;
    std::vector<std::uint8_t> low;
    std::vector<std::uint8_t> high;
    std::vector<std::uint8_t> scales;
};

class Q6Table {
public:
    explicit Q6Table(int d = kQ6D, int vocab = kVocab, const std::vector<std::int32_t>& ids = {})
        : d_(d), vocab_(vocab), groups_(d_ / kQ6Group),
          low_plane_bytes_(static_cast<std::size_t>(vocab_) * groups_ * 32),
          high_offset_(align_up(low_plane_bytes_, 256)),
          high_plane_bytes_(static_cast<std::size_t>(vocab_) * groups_ * 16),
          scale_offset_(high_offset_ + align_up(high_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(vocab_) * groups_ * 2) {
        for (const std::int32_t row : ids.empty() ? repeated_ids(8) : ids) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::Q6_G64_FP16;
        result.layout           = QuantLayout::RowSplit;
        result.scale_dtype      = DType::FP16;
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base;
        result.qhigh            = base + high_offset_;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = high_plane_bytes_;
        result.group_size       = kQ6Group;
        result.group            = kQ6Group;
        result.ndim             = 2;
        result.shape[0]         = vocab_;
        result.shape[1]         = d_;
        result.padded_shape[0]  = vocab_;
        result.padded_shape[1]  = d_;
        result.n                = vocab_;
        result.k                = d_;
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(d_) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Q6Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("Q6 oracle row was not materialized");
            for (std::int32_t d = 0; d < d_; ++d) {
                const std::int32_t group = d / kQ6Group;
                const std::int32_t lane  = d % kQ6Group;
                const std::uint32_t low =
                    (row->low[static_cast<std::size_t>(group) * 32 + lane / 2] >>
                     ((lane & 1) * 4)) &
                    0x0fu;
                const std::int32_t bit = lane * 2;
                const std::uint32_t high =
                    (row->high[static_cast<std::size_t>(group) * 16 + bit / 8] >> (bit & 7)) &
                    0x03u;
                const std::uint32_t encoded = low | (high << 4);
                const int code = (encoded & 0x20u) != 0 ? static_cast<int>(encoded) - 64
                                                        : static_cast<int>(encoded);
                const double scale =
                    static_cast<double>(f16_to_f32(load_u16_le(row->scales, group * 2)));
                result[t * static_cast<std::size_t>(d_) + d] = static_cast<double>(code) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Q6Row& row : rows_) {
            std::vector<std::uint8_t> got(row.low.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  static_cast<std::size_t>(row.id) * groups_ * 32);
            failures += verify_exact(label, got, row.low);
            got.resize(row.high.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  high_offset_ + static_cast<std::size_t>(row.id) * groups_ * 16);
            failures += verify_exact(label, got, row.high);
            got.resize(row.scales.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * groups_ * 2);
            failures += verify_exact(label, got, row.scales);
        }
        return failures;
    }

private:
    const Q6Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Q6Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Q6Row row{id, std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 32),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 16),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 2)};
        for (std::int32_t group = 0; group < groups_; ++group) {
            const std::uint16_t scale =
                f32_to_f16(0.0013f + 0.00037f * static_cast<float>((id + group * 3) % 11));
            store_u16_le(row.scales, static_cast<std::size_t>(group) * 2, scale);
            for (std::int32_t lane = 0; lane < kQ6Group; ++lane) {
                int code = ((id % 61 + group * 17 + lane * 11) & 63) - 32;
                if (lane == 0) code = -32;
                if (lane == 1) code = 31;
                if (lane == 2) code = 0;
                const std::uint32_t encoded =
                    static_cast<std::uint32_t>(static_cast<std::uint8_t>(code)) & 0x3fu;
                auto& low = row.low[static_cast<std::size_t>(group) * 32 + lane / 2];
                low |= static_cast<std::uint8_t>((encoded & 0x0fu) << ((lane & 1) * 4));
                const std::int32_t bit = lane * 2;
                row.high[static_cast<std::size_t>(group) * 16 + bit / 8] |=
                    static_cast<std::uint8_t>(((encoded >> 4) & 0x03u) << (bit & 7));
            }
        }
        payload_.copy_from_host(row.low.data(), row.low.size(),
                                static_cast<std::size_t>(id) * groups_ * 32);
        payload_.copy_from_host(row.high.data(), row.high.size(),
                                high_offset_ + static_cast<std::size_t>(id) * groups_ * 16);
        payload_.copy_from_host(row.scales.data(), row.scales.size(),
                                scale_offset_ + static_cast<std::size_t>(id) * groups_ * 2);
        rows_.push_back(std::move(row));
    }

    std::int32_t d_, vocab_, groups_;
    std::size_t low_plane_bytes_;
    std::size_t high_offset_;
    std::size_t high_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Q6Row> rows_;
};

struct Q8Row {
    std::int32_t id;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
};

class Q8Table {
public:
    explicit Q8Table(std::int32_t d, std::int32_t vocab = kVocab,
                     const std::vector<std::int32_t>& fixture_ids = {})
        : d_(d), vocab_(vocab), groups_(d / kQ8Group),
          code_plane_bytes_(static_cast<std::size_t>(vocab) * d),
          scale_offset_(align_up(code_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(vocab) * groups_ * 2) {
        const std::vector<std::int32_t> rows = !fixture_ids.empty() ? fixture_ids
                                               : d == 5120          ? dflash2_fixture_ids()
                                                                    : repeated_ids(8);
        for (const std::int32_t row : rows) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::Q8_G32_FP16;
        result.layout           = QuantLayout::RowSplit;
        result.scale_dtype      = DType::FP16;
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base;
        result.qhigh            = nullptr;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = 0;
        result.group_size       = kQ8Group;
        result.group            = kQ8Group;
        result.ndim             = 2;
        result.shape[0]         = vocab_;
        result.shape[1]         = d_;
        result.padded_shape[0]  = vocab_;
        result.padded_shape[1]  = d_;
        result.n                = vocab_;
        result.k                = d_;
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(d_) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Q8Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("Q8 oracle row was not materialized");
            for (std::int32_t d = 0; d < d_; ++d) {
                const std::uint8_t raw = row->codes[d];
                const int code = raw < 0x80u ? static_cast<int>(raw) : static_cast<int>(raw) - 256;
                const double scale     = static_cast<double>(f16_to_f32(
                    load_u16_le(row->scales, static_cast<std::size_t>(d / kQ8Group) * 2)));
                result[t * static_cast<std::size_t>(d_) + d] = static_cast<double>(code) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Q8Row& row : rows_) {
            std::vector<std::uint8_t> got(row.codes.size());
            payload_.copy_to_host(got.data(), got.size(), static_cast<std::size_t>(row.id) * d_);
            failures += verify_exact(label, got, row.codes);
            got.resize(row.scales.size());
            payload_.copy_to_host(got.data(), got.size(),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * groups_ * 2);
            failures += verify_exact(label, got, row.scales);
        }
        return failures;
    }

private:
    const Q8Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Q8Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Q8Row row{id, std::vector<std::uint8_t>(d_),
                  std::vector<std::uint8_t>(static_cast<std::size_t>(groups_) * 2)};
        for (std::int32_t group = 0; group < groups_; ++group) {
            const std::uint16_t scale =
                id == kDFlash2MaskToken && group == 0 ? std::uint16_t{0x3c04}
                : id == kDFlash2MaskToken && group == 1
                    ? std::uint16_t{1}
                    : f32_to_f16(0.00091f + 0.00023f * static_cast<float>((id + group * 5) % 13));
            store_u16_le(row.scales, static_cast<std::size_t>(group) * 2, scale);
            for (std::int32_t lane = 0; lane < kQ8Group; ++lane) {
                int code = ((id % 251 + group * 29 + lane * 17) % 255) - 127;
                if (lane == 0) code = -127;
                if (lane == 1) code = 127;
                if (lane == 2) code = 0;
                if (lane == 3) code = -1;
                if (lane == 4) code = 1;
                row.codes[static_cast<std::size_t>(group) * kQ8Group + lane] =
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
            }
        }
        payload_.copy_from_host(row.codes.data(), row.codes.size(),
                                static_cast<std::size_t>(id) * d_);
        payload_.copy_from_host(row.scales.data(), row.scales.size(),
                                scale_offset_ + static_cast<std::size_t>(id) * groups_ * 2);
        rows_.push_back(std::move(row));
    }

    std::int32_t d_;
    std::int32_t vocab_;
    std::int32_t groups_;
    std::size_t code_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Q8Row> rows_;
};

struct Fp8Row {
    std::int32_t id;
    std::vector<std::uint8_t> codes;
    std::uint16_t scale;
};

class Fp8Table {
public:
    Fp8Table()
        : code_plane_bytes_(static_cast<std::size_t>(kVocab) * kFp8D),
          scale_offset_(align_up(code_plane_bytes_, 256)),
          payload_(scale_offset_ + static_cast<std::size_t>(kVocab) * 2) {
        for (const std::int32_t row : dflash2_fixture_ids()) {
            if (find(row) == nullptr) add_row(row);
        }
    }

    Weight weight() {
        auto* base = static_cast<std::uint8_t*>(payload_.data());
        Weight result{};
        result.qtype            = QType::FP8_E4M3FN_ROW_BF16;
        result.layout           = QuantLayout::RowScale;
        result.scale_dtype      = DType::BF16;
        result.payload          = base;
        result.payload_bytes    = payload_.bytes();
        result.qdata            = base;
        result.qhigh            = nullptr;
        result.scales           = base + scale_offset_;
        result.high_plane_bytes = 0;
        result.group_size       = kFp8D;
        result.group            = kFp8D;
        result.ndim             = 2;
        result.shape[0]         = kVocab;
        result.shape[1]         = kFp8D;
        result.padded_shape[0]  = kVocab;
        result.padded_shape[1]  = kFp8D;
        result.n                = kVocab;
        result.k                = kFp8D;
        result.scale_ne[0]      = kVocab;
        result.scale_nb[0]      = 2;
        result.scale_nb[1]      = static_cast<std::int64_t>(kVocab) * 2;
        result.scale_nb[2]      = result.scale_nb[1];
        result.scale_nb[3]      = result.scale_nb[1];
        return result;
    }

    std::vector<double> oracle(const std::vector<std::int32_t>& ids) const {
        std::vector<double> result(static_cast<std::size_t>(kFp8D) * ids.size());
        for (std::size_t t = 0; t < ids.size(); ++t) {
            const Fp8Row* row = find(ids[t]);
            if (row == nullptr) throw std::out_of_range("FP8 oracle row was not materialized");
            const double scale = static_cast<double>(bf16_to_f32(row->scale));
            for (std::int32_t d = 0; d < kFp8D; ++d) {
                result[t * static_cast<std::size_t>(kFp8D) + d] =
                    decode_e4m3fn(row->codes[static_cast<std::size_t>(d)]) * scale;
            }
        }
        return result;
    }

    int verify_unchanged(const char* label) const {
        int failures = payload_.verify_guards(label);
        for (const Fp8Row& row : rows_) {
            std::vector<std::uint8_t> got(row.codes.size());
            payload_.copy_to_host(got.data(), got.size(), static_cast<std::size_t>(row.id) * kFp8D);
            failures += verify_exact(label, got, row.codes);
            std::uint8_t scale_bytes[2]{};
            payload_.copy_to_host(scale_bytes, sizeof(scale_bytes),
                                  scale_offset_ + static_cast<std::size_t>(row.id) * 2);
            const std::uint16_t scale = static_cast<std::uint16_t>(scale_bytes[0]) |
                                        static_cast<std::uint16_t>(scale_bytes[1] << 8);
            if (scale != row.scale) {
                std::cerr << label << " scale changed for row " << row.id << '\n';
                ++failures;
            }
        }
        return failures;
    }

private:
    const Fp8Row* find(std::int32_t id) const {
        const auto it = std::find_if(rows_.begin(), rows_.end(),
                                     [id](const Fp8Row& row) { return row.id == id; });
        return it == rows_.end() ? nullptr : &*it;
    }

    void add_row(std::int32_t id) {
        Fp8Row row{id, std::vector<std::uint8_t>(kFp8D),
                   id == 0    ? std::uint16_t{0}
                   : id == 1  ? std::uint16_t{1}
                   : id == 42 ? std::uint16_t{0x0080}
                   : id == kDFlash2MaskToken
                       ? f32_to_bf16(1.15625f)
                       : f32_to_bf16(0.0017f + 0.00031f * static_cast<float>(id % 13))};
        for (std::int32_t d = 0; d < kFp8D; ++d) {
            auto code = static_cast<std::uint8_t>(d + id * 37);
            if ((code & 0x7fu) == 0x7fu) --code;
            row.codes[d] = id == 0 ? 0 : code;
        }
        payload_.copy_from_host(row.codes.data(), row.codes.size(),
                                static_cast<std::size_t>(id) * kFp8D);
        const std::uint8_t scale_bytes[]{static_cast<std::uint8_t>(row.scale),
                                         static_cast<std::uint8_t>(row.scale >> 8)};
        payload_.copy_from_host(scale_bytes, sizeof(scale_bytes),
                                scale_offset_ + static_cast<std::size_t>(id) * 2);
        rows_.push_back(std::move(row));
    }

    std::size_t code_plane_bytes_;
    std::size_t scale_offset_;
    GuardedDeviceBuffer payload_;
    std::vector<Fp8Row> rows_;
};

template <typename Table>
int run_quantized_case(const char* label, Table& table, const std::vector<std::int32_t>& ids,
                       std::int32_t d, bool replay = false, std::size_t output_offset = 0,
                       bool reverse_rows = false) {
    GuardedDeviceBuffer device_ids(ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer output(static_cast<std::size_t>(d) * ids.size() * 2 + output_offset);
    Tensor input(device_ids.data(), DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor result(static_cast<std::uint8_t*>(output.data()) + output_offset, DType::BF16,
                  {d, static_cast<std::int32_t>(ids.size())});
    Weight weight = table.weight();
    DeviceContext device;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    const auto launch = [&] { ops::embedding(input, weight, result, device.stream); };
    int failures      = 0;
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        auto selected = ids;
        if (phase != 0) {
            if (reverse_rows)
                std::reverse(selected.begin(), selected.end());
            else
                selected = dflash2_ids(ids.size(), true);
        }
        device_ids.copy_from_host(selected.data(), selected.size() * 4);
        output.fill(0x7d);
        cuda_synchronize();
        if (replay && phase == 0) {
            definition.capture(device.stream, launch);
            graph.instantiate(definition);
        }
        if (replay)
            graph.launch(device.stream);
        else
            launch();
        cuda_synchronize(device.stream);
        failures += verify_quantized(label, output, table.oracle(selected), output_offset);
        failures += output.verify_guards(label) + verify_input(label, device_ids, selected);
        failures += table.verify_unchanged(label);
        if (output_offset) {
            std::vector<std::uint8_t> prefix(output_offset);
            output.copy_to_host(prefix.data(), prefix.size());
            failures += verify_exact(label, prefix, std::vector<std::uint8_t>(output_offset, 0x7d));
        }
    }
    return failures;
}

int check_assistant_input(const Weight& table, const Tensor& ids, int d,
                          const std::vector<std::uint16_t>& embedded) {
    const int batch = ids.ne[0];
    const int count = d * batch;
    std::vector<std::uint16_t> carry(count), expected(2 * count);
    for (int i = 0; i < count; ++i) carry[i] = static_cast<std::uint16_t>(i * 31);
    carry.push_back(0x5a5a);
    auto src = to_device(carry);
    const Tensor hidden(src.p, DType::BF16, {d, batch});
    GuardedDeviceBuffer dst(2 * count * sizeof(std::uint16_t));
    Tensor out(dst.data(), DType::BF16, {2 * d, batch});
    int failures = 0;
    for (float gain : {1.0F, std::sqrt(static_cast<float>(d))}) {
        for (int i = 0; i < count; ++i) {
            const int pos     = i + (i / d) * d;
            expected[pos]     = f32_to_bf16(bf16_to_f32(embedded[i]) * gain);
            expected[pos + d] = carry[i];
        }
        if (!ops::try_embedding_with_hidden(ids, table, hidden, gain, out, nullptr)) {
            std::cerr << "assistant input refused aligned rows\n";
            return failures + 1;
        }
        cuda_synchronize();
        failures += verify_exact("assistant input", guarded_to_host<std::uint16_t>(dst, 2 * count),
                                 expected);
        failures += dst.verify_guards("assistant input");
    }
    const Tensor shifted(static_cast<std::uint16_t*>(src.p) + 1, DType::BF16, {d, batch});
    if (ops::try_embedding_with_hidden(ids, table, shifted, 1.f, out, nullptr)) ++failures;
    failures += verify_exact("assistant preserved carry",
                             from_device<std::uint16_t>(src, count + 1), carry);
    return failures;
}

template <typename Table>
int masked_quantized_case(Table& table, int d, int anchor, int mask) {
    constexpr int batch = 3;
    int failures        = 0;
    for (int width : {1, 4, 5, 6, 7, 9, 10, 13, 14, 16}) {
        const int columns                       = width * batch;
        const std::vector<std::int32_t> anchors = {0, anchor, anchor}, lengths = {15, 63, 1024},
                                        valid = {1, width, (width + 1) / 2};
        std::vector<std::int32_t> expected_ids(columns, mask), expected_positions(columns);
        for (int r = 0; r < batch; ++r) {
            expected_ids[r * width] = anchors[r];
            for (int j = 0; j < width; ++j)
                expected_positions[r * width + j] = lengths[r] + std::min(j, valid[r] - 1);
        }
        auto aa = to_device(anchors), ll = to_device(lengths), vv = to_device(valid);
        GuardedDeviceBuffer ii(columns * 4), pp(columns * 4), yy(d * columns * 2);
        Tensor ids(ii.data(), DType::I32, {width, batch}),
            pos(pp.data(), DType::I32, {width, batch});
        Tensor out(yy.data(), DType::BF16, {d, columns});
        ops::masked_embedding(Tensor(aa.p, DType::I32, {batch}), Tensor(ll.p, DType::I32, {batch}),
                              Tensor(vv.p, DType::I32, {batch}), mask, table.weight(), ids, pos,
                              out, nullptr);
        cuda_synchronize();
        failures += verify_quantized("masked quantized rows", yy, table.oracle(expected_ids));
        failures +=
            verify_exact("masked ids", guarded_to_host<std::int32_t>(ii, columns), expected_ids);
        failures += verify_exact("masked positions", guarded_to_host<std::int32_t>(pp, columns),
                                 expected_positions);
        failures +=
            ii.verify_guards("ids") + pp.verify_guards("positions") + yy.verify_guards("rows");
        // A full block ignores poisoned old extents and supplies the
        // live-column counts for the following attention operators.
        Tensor extent(vv.p, DType::I32, {batch});
        vv.fill(0xFF);
        ops::full_masked_embedding(Tensor(aa.p, DType::I32, {batch}),
                                   Tensor(ll.p, DType::I32, {batch}), extent, mask, table.weight(),
                                   ids, pos, out, nullptr);
        cuda_synchronize();
        for (int i = 0; i < columns; ++i) expected_positions[i] = lengths[i / width] + i % width;
        failures += verify_exact("full extents", from_device<std::int32_t>(vv, batch),
                                 std::vector<std::int32_t>(batch, width));
        failures += verify_quantized("full quantized rows", yy, table.oracle(expected_ids));
        failures += verify_exact("full positions", guarded_to_host<std::int32_t>(pp, columns),
                                 expected_positions);
        failures +=
            verify_exact("full ids", guarded_to_host<std::int32_t>(ii, columns), expected_ids);
        failures += ii.verify_guards("full ids") + pp.verify_guards("full positions") +
                    yy.verify_guards("full rows");
        if (width == 1) {
            std::vector<std::uint16_t> embedded;
            for (double value : table.oracle(anchors))
                embedded.push_back(f32_to_bf16(static_cast<float>(value)));
            failures += check_assistant_input(table.weight(), Tensor(aa.p, DType::I32, {batch}), d,
                                              embedded);
        }
        failures += table.verify_unchanged("masked table");
    }
    return failures;
}

template <typename Table>
int qualify_dflash2(const char* format, Table& table, std::size_t aligned_offset) {
    int failures = 0;
    for (int t = 1; t <= 128; ++t) {
        const std::string label = std::string("embedding ") + format + " T=" + std::to_string(t);
        failures += run_quantized_case(label.c_str(), table, dflash2_ids(t), 5120);
    }
    for (int t :
         {1, 2, 7, 8, 15, 16, 63, 64, 65, 96, 127, 128, 129, 175, 176, 177, 256, 1024, 2048}) {
        const std::string label =
            std::string("embedding ") + format + " Graph T=" + std::to_string(t);
        failures += run_quantized_case(label.c_str(), table, dflash2_ids(t), 5120, true);
    }
    failures += run_quantized_case(format, table, dflash2_ids(1, true), 5120);
    for (int t : {3, 257})
        failures += run_quantized_case(format, table, dflash2_ids(t), 5120, true, aligned_offset);
    return failures;
}

int test_q6() {
    Q6Table table;
    int failures = 0;
    // The full-block count ignores a partial block at the end of each row.
    for (int width : {1024, 1152, 1536}) {
        Q6Table q6(width, 7, {1, 2, 6});
        Q8Table q8(width, 7, {1, 2, 6});
        const int boundary = (511 + width / 512) / (width / 512);
        for (int count : {boundary - 1, boundary, boundary + 1}) {
            std::vector<std::int32_t> ids(count, 2);
            ids.front()       = 6;
            ids.back()        = 1;
            const bool replay = count == boundary;
            failures += run_quantized_case("narrow Q6", q6, ids, width, replay, 0, true);
            failures += run_quantized_case("narrow Q8", q8, ids, width, replay, 0, true);
        }
    }
    failures +=
        run_quantized_case("embedding Q6 offset output", table, repeated_ids(17), kQ6D, false, 2);
    failures +=
        run_quantized_case("embedding Q6 graph", table, repeated_ids(33), kQ6D, true, 0, true);
    failures += run_quantized_case("embedding Q6 [248320,5120] T=1", table, repeated_ids(1), kQ6D);
    failures += run_quantized_case("embedding Q6 [248320,5120] T=7", table, repeated_ids(7), kQ6D);
    failures +=
        run_quantized_case("embedding Q6 [248320,5120] T=128", table, repeated_ids(128), kQ6D);
    // 204 and 205 tokens straddle the 2 MiB BF16 output threshold.
    failures += run_quantized_case("embedding Q6 below 2 MiB", table, repeated_ids(204), kQ6D);
    failures += run_quantized_case("embedding Q6 over 2 MiB graph", table, repeated_ids(205), kQ6D,
                                   true, 0, true);
    failures +=
        run_quantized_case("embedding Q6 long offset", table, repeated_ids(512), kQ6D, false, 2);
    failures += masked_quantized_case(table, kQ6D, kVocab - 1, kMaskToken);
    return failures;
}

int test_q8() {
    int failures = 0;
    for (const std::int32_t d : {kQ8VisionD, kQ8TextD}) {
        Q8Table table(d);
        failures +=
            masked_quantized_case(table, d, kVocab - 1, d == 5120 ? kDFlash2MaskToken : kMaskToken);
        if (d == 5120) {
            failures += qualify_dflash2("Q8 [248320,5120]", table, 2);
            continue;
        }
        for (const std::size_t t : {1u, 6u, 16u, 1024u}) {
            const std::string label = "embedding Q8 [248320," + std::to_string(d) +
                                      "] T=" + std::to_string(static_cast<unsigned long long>(t));
            failures += run_quantized_case(label.c_str(), table, repeated_ids(t), d);
        }
    }
    return failures;
}

// Gemma 4 ties its output head to a Q8 table of 262144 rows: [262144,2816] for 26B-A4B and
// [262144,5376] for 31B. The ids reach past the 248320 rows of the other registered tables, so a
// launcher that assumed that vocabulary would read the wrong rows or none.
constexpr std::int32_t kGemma4Vocab = 262144;

std::vector<std::int32_t> gemma4_ids(std::size_t count) {
    constexpr std::int32_t values[] = {
        0, 1, 2, 106, 248319, 248320, 255999, kGemma4Vocab - 1, 131072, 7,
    };
    std::vector<std::int32_t> result(count);
    for (std::size_t i = 0; i < count; ++i) result[i] = values[(i * 7) % std::size(values)];
    return result;
}

int test_q8_gemma4() {
    int failures = 0;
    for (int width : {2816, 4096, 5376}) {
        Q8Table table(width, 7, {1, 2, 6});
        const int boundary = (2047 + width / 1024) / (width / 1024);
        for (int count : {boundary - 1, boundary, boundary + 1}) {
            std::vector<std::int32_t> ids(count, 2);
            ids.front() = 6;
            ids.back()  = 1;
            failures += run_quantized_case("Q8 octet threshold", table, ids, width,
                                           count == boundary, 0, true);
            if (count == boundary)
                failures += run_quantized_case("Q8 quartet fallback", table, ids, width, false, 8);
        }
    }
    for (const std::int32_t d : {2816, 5376}) {
        Q8Table table(d, kGemma4Vocab, gemma4_ids(10));
        failures += masked_quantized_case(table, d, kGemma4Vocab - 1, 255999);
        for (const std::size_t t : {1u, 6u, 7u, 16u, 129u, 1024u}) {
            const std::string label = "embedding Q8 [262144," + std::to_string(d) +
                                      "] T=" + std::to_string(static_cast<unsigned long long>(t));
            failures += run_quantized_case(label.c_str(), table, gemma4_ids(t), d);
        }
        failures += run_quantized_case("embedding Q8 Gemma 4 graph", table, gemma4_ids(19), d, true,
                                       0, true);
        // An odd output offset keeps the scalar reader honest about two-byte alignment.
        failures += run_quantized_case("embedding Q8 Gemma 4 offset output", table, gemma4_ids(5),
                                       d, false, 2);
    }
    return failures;
}

int masked_rms_case(const Weight& table, int d, bool full) {
    constexpr int width = 8, batch = 2;
    constexpr float eps = 1.e-6F;
    auto anchors = to_device(std::vector<int>{1, 2}), lengths = to_device(std::vector<int>{21, 31});
    auto live = to_device(std::vector<int>{3, 1});
    std::vector<float> gains(d);
    fill_uniform(gains, 419, -1.5F, 1.5F);
    auto gain = to_device_bf16(gains);
    Tensor a(anchors.p, DType::I32, {batch}), l(lengths.p, DType::I32, {batch}),
        v(live.p, DType::I32, {batch});
    Tensor w(gain.p, DType::BF16, {d});
    GuardedDeviceBuffer ii(width * batch * 4), pp(width * batch * 4), yy(d * width * batch * 2),
        nn(d * width * batch * 2);
    Tensor ids(ii.data(), DType::I32, {width, batch}), pos(pp.data(), DType::I32, {width, batch});
    Tensor y(yy.data(), DType::BF16, {d, width * batch}),
        n(nn.data(), DType::BF16, {d, width * batch});
    if (full)
        ops::full_masked_embedding(a, l, v, 6, table, ids, pos, y, nullptr);
    else
        ops::masked_embedding(a, l, v, 6, table, ids, pos, y, nullptr);
    ops::rmsnorm(y, w, eps, false, n, nullptr);
    cuda_synchronize();
    auto old      = guarded_to_host<std::uint16_t>(nn, d * width * batch);
    auto residual = guarded_to_host<std::uint16_t>(yy, d * width * batch);
    nn.fill(0x5d);
    yy.fill(0x2a);
    if (ops::try_masked_embedding_rms(a, l, v, 6, table, ids, pos, y, w, y, eps, full, nullptr))
        return 1;
    const bool joined =
        ops::try_masked_embedding_rms(a, l, v, 6, table, ids, pos, y, w, n, eps, full, nullptr);
    cuda_synchronize();
    if (joined != (table.qtype == QType::BF16 || d <= 4096)) return 1;
    if (!joined) return 0;
    return verify_exact("masked RMS", guarded_to_host<std::uint16_t>(nn, old.size()), old) +
           verify_exact("masked residual", guarded_to_host<std::uint16_t>(yy, residual.size()),
                        residual) +
           nn.verify_guards("masked RMS") + yy.verify_guards("masked residual");
}

int test_masked_rms() {
    int failures = 0;
    for (int d : {2048, 2816, 4096, 5120}) {
        Q8Table q8(d, 7, {1, 2, 6});
        Q6Table q6(d, 7, {1, 2, 6});
        std::vector<float> weights(7 * d);
        fill_uniform(weights, 428, -1.F, 1.F);
        auto data = to_device_bf16(weights);
        Weight dense{};
        dense.qtype    = QType::BF16;
        dense.layout   = QuantLayout::Contiguous;
        dense.qdata    = data.p;
        dense.ndim     = 2;
        dense.shape[0] = 7;
        dense.shape[1] = d;
        for (bool full : {true, false}) {
            failures += masked_rms_case(q6.weight(), d, full);
            failures += masked_rms_case(q8.weight(), d, full);
            failures += masked_rms_case(dense, d, full);
        }
    }
    return failures;
}

int test_fp8() {
    Fp8Table table;
    int failures = 0;
    failures += masked_quantized_case(table, kFp8D, kVocab - 1, kDFlash2MaskToken);
    failures += qualify_dflash2("FP8 [248320,5120]", table, 4);
    const std::vector<std::int32_t> ids = {0};
    GuardedDeviceBuffer device_ids(sizeof(std::int32_t));
    device_ids.copy_from_host(ids.data(), sizeof(std::int32_t));
    GuardedDeviceBuffer output(static_cast<std::size_t>(kFp8D) * sizeof(std::uint16_t));
    Tensor input(device_ids.data(), DType::I32, {1});
    Tensor result(output.data(), DType::BF16, {kFp8D, 1});
    Weight invalid      = table.weight();
    invalid.scale_dtype = DType::FP16;
    try {
        ops::embedding(input, invalid, result, nullptr);
        std::cerr << "embedding FP8 accepted malformed row-scale metadata\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

int check_embed_join(const Weight& table, int d, int t, bool offset = false) {
    constexpr float eps = 1.e-6F;
    std::vector<std::int32_t> ids(t);
    for (int i = 0; i < t; ++i) ids[i] = i % 3 == 0 ? 6 : i % 3;
    auto di = to_device(ids);
    std::vector<float> in(d * t), a(d), b(d);
    fill_uniform(in, 151, -1.5F, 1.5F);
    fill_uniform(a, 153, -1.0F, 1.0F);
    fill_uniform(b, 157, -1.0F, 1.0F);
    auto dx = to_device_bf16(in), da = to_device_bf16(a), db = to_device_bf16(b);
    Tensor input(di.p, DType::I32, {t});
    Tensor hidden(dx.p, DType::BF16, {d, t});
    Tensor wa(da.p, DType::BF16, {d}), wb(db.p, DType::BF16, {d});
    GuardedDeviceBuffer tmp(2 * d * t), got(4 * d * t), expected(4 * d * t);
    Tensor e(tmp.data(), DType::BF16, {d, t});
    Tensor out(got.data(), DType::BF16, {2 * d, t});
    Tensor ref(expected.data(), DType::BF16, {2 * d, t});
    const auto run = [&](const Tensor& x, float epsilon) {
        if (offset)
            return ops::try_embedding_mtp_pack(input, table, wa, x, wb, epsilon, out, nullptr);
        return ops::try_embedding_norm_concat(input, table, wa, x, wb, epsilon, out, nullptr);
    };
    got.fill(0xd7);
    Tensor alias(out.data, DType::BF16, {d, t});
    if (run(alias, eps) || run(hidden, 0.0F)) return 1;
    const bool joined = run(hidden, eps);
    if (joined != ((offset ? d >= 1024 && d <= 8192 : d > 2048 && d <= 3072) && t <= 16)) return 1;
    if (!joined) return got.verify_guards("declined embedding join");
    ops::embedding(input, table, e, nullptr);
    if (offset) {
        if (!ops::try_mtp_norm_pack(e, hidden, wa, wb, eps, ref, nullptr)) return 1;
    } else if (!ops::try_rmsnorm_concat(e, wa, hidden, wb, eps, ref, nullptr))
        return 1;
    cuda_synchronize();
    return verify_exact("embedding + norm concat",
                        from_device<std::uint16_t>(expected.data(), 2 * d * t),
                        from_device<std::uint16_t>(got.data(), 2 * d * t)) +
           got.verify_guards("embedding join");
}

int test_embed_join() {
    int failures = 0;
    for (int d : {1024, 2048, 2176, 2688, 3072, 3200, 4096, 5120, 6144, 8192}) {
        Q8Table q8(d, 7, {1, 2, 6});
        Q6Table q6(d, 7, {1, 2, 6});
        std::vector<float> weights(7 * d);
        fill_uniform(weights, 159, -1.0F, 1.0F);
        auto data = to_device_bf16(weights);
        Weight dense{};
        dense.qtype    = QType::BF16;
        dense.layout   = QuantLayout::Contiguous;
        dense.qdata    = data.p;
        dense.ndim     = 2;
        dense.shape[0] = 7;
        dense.shape[1] = d;
        for (int t : {1, 3, 16, 17}) {
            failures += check_embed_join(dense, d, t);
            failures += check_embed_join(q8.weight(), d, t);
            failures += check_embed_join(q6.weight(), d, t);
            failures += check_embed_join(dense, d, t, true);
            failures += check_embed_join(q8.weight(), d, t, true);
            failures += check_embed_join(q6.weight(), d, t, true);
        }
    }
    return failures;
}

int test_dense() {
    std::vector<std::uint16_t> table(static_cast<std::size_t>(kDenseRows) * kDenseD);
    for (std::int32_t row = 0; row < kDenseRows; ++row) {
        for (std::int32_t d = 0; d < kDenseD; ++d) {
            const float value = std::sin(static_cast<float>(row * 17 + d) * 0.03125f) +
                                static_cast<float>((row + d) % 13 - 6) * 0.125f;
            table[static_cast<std::size_t>(row) * kDenseD + d] = f32_to_bf16(value);
        }
    }
    const std::vector<std::int32_t> ids = {0, kDenseRows - 1, 17, 17, 1024, 1, 2299};
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(kDenseD) * ids.size());
    for (std::size_t t = 0; t < ids.size(); ++t) {
        std::copy_n(table.data() + static_cast<std::size_t>(ids[t]) * kDenseD, kDenseD,
                    expected.data() + t * kDenseD);
    }

    GuardedDeviceBuffer device_table(table.size() * sizeof(std::uint16_t));
    device_table.copy_from_host(table.data(), table.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_ids(ids.size() * sizeof(std::int32_t));
    device_ids.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer output(expected.size() * sizeof(std::uint16_t));
    output.fill(0x7d);

    Weight weight{};
    weight.qtype           = QType::BF16;
    weight.layout          = QuantLayout::Contiguous;
    weight.payload         = device_table.data();
    weight.payload_bytes   = device_table.bytes();
    weight.qdata           = device_table.data();
    weight.ndim            = 2;
    weight.shape[0]        = kDenseRows;
    weight.shape[1]        = kDenseD;
    weight.padded_shape[0] = kDenseRows;
    weight.padded_shape[1] = kDenseD;
    weight.n               = kDenseRows;
    weight.k               = kDenseD;

    Tensor input(device_ids.data(), DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor result(output.data(), DType::BF16, {kDenseD, static_cast<std::int32_t>(ids.size())});
    ops::embedding(input, weight, result, nullptr);
    cuda_synchronize();

    int failures = verify_exact("embedding BF16 [2304,1152]",
                                guarded_to_host<std::uint16_t>(output, expected.size()), expected);
    failures += output.verify_guards("embedding BF16 output");
    // A view starting one BF16 after the allocation cannot use a vector store.
    GuardedDeviceBuffer shifted((expected.size() + 1) * sizeof(std::uint16_t));
    shifted.fill(0x7d);
    Tensor view(static_cast<std::uint16_t*>(shifted.data()) + 1, DType::BF16,
                {kDenseD, static_cast<std::int32_t>(ids.size())});
    ops::embedding(input, weight, view, nullptr);
    cuda_synchronize();
    auto with_prefix = expected;
    with_prefix.insert(with_prefix.begin(), 0x7d7d);
    failures +=
        verify_exact("unaligned dense output",
                     guarded_to_host<std::uint16_t>(shifted, with_prefix.size()), with_prefix);
    failures += shifted.verify_guards("unaligned dense output");
    failures += verify_input("embedding BF16 ids", device_ids, ids);
    failures += device_table.verify_guards("embedding BF16 table");
    failures += verify_exact("embedding BF16 table",
                             guarded_to_host<std::uint16_t>(device_table, table.size()), table);
    failures += check_assistant_input(weight, input, kDenseD, expected);
    // A table format no path reads names itself (here a number no QType holds), so the load error
    // says what to fix.
    weight.qtype = static_cast<QType>(250);
    try {
        ops::embedding(input, weight, result, nullptr);
        std::cerr << "embedding accepted a table of an unknown format\n";
        ++failures;
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("stored as unknown (format 250)") ==
            std::string_view::npos) {
            std::cerr << "embedding unsupported-table error does not name it: " << error.what()
                      << "\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    try {
        failures += test_dense();
        failures += test_embed_join();
        failures += test_q6();
        failures += test_q8();
        failures += test_q8_gemma4();
        failures += test_masked_rms();
        failures += test_fp8();
    } catch (const std::exception& error) {
        std::cerr << "embedding test exception: " << error.what() << '\n';
        return 1;
    }

    std::cout << (failures == 0 ? "OK" : "FAIL") << " embedding correctness\n";
    return failures == 0 ? 0 : 1;
}
