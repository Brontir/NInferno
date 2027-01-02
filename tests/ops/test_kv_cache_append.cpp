#include "ninferno/ops/kv_cache_append.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/rope.h"
#include "ops/op_tester.h"
#include "core/decode_graph.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr int kHeadDim            = 128;
constexpr int kKVHeads            = 8;
constexpr int kPage               = 64;
constexpr int kLogicalPages       = 3;
constexpr int kPhysicalPages      = 6;
constexpr int kDFlash2Window      = 2048;
constexpr int kDFlashWindow       = 4096;
constexpr int kFullHeadDim        = 256;
constexpr int kFullGroup          = 64;
constexpr int kFullGroups         = kFullHeadDim / kFullGroup;
constexpr int kFullFp8Groups      = 1;
constexpr int kFullNvfp4Group     = 16;
constexpr int kFullNvfp4Groups    = kFullHeadDim / kFullNvfp4Group;
constexpr int kFullNvfp4CodeBytes = kFullHeadDim / 2;

struct TestVectorLayout {
    DType code_dtype;
    int code_extent;
    DType scale_dtype;
    int scale_extent;
};

struct TestCacheLayout {
    TestVectorLayout key;
    TestVectorLayout value;
};

TestCacheLayout test_cache_layout(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return {{DType::BF16, kFullHeadDim, DType::U8, 0},
                {DType::FP16, kFullHeadDim, DType::U8, 0}};
    case KvCacheStorage::Int8Group64:
        return {{DType::I8, kFullHeadDim, DType::FP16, kFullGroups},
                {DType::I8, kFullHeadDim, DType::FP16, kFullGroups}};
    case KvCacheStorage::Fp8E4M3Row256:
        return {{DType::FP8_E4M3FN, kFullHeadDim, DType::FP16, kFullFp8Groups},
                {DType::FP8_E4M3FN, kFullHeadDim, DType::FP16, kFullFp8Groups}};
    case KvCacheStorage::Nvfp4Group16:
        return {{DType::U8, kFullNvfp4CodeBytes, DType::U8, kFullNvfp4Groups},
                {DType::U8, kFullNvfp4CodeBytes, DType::U8, kFullNvfp4Groups}};
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {{DType::FP8_E4M3FN, kFullHeadDim, DType::FP16, kFullFp8Groups},
                {DType::U8, kFullNvfp4CodeBytes, DType::U8, kFullNvfp4Groups}};
    }
    throw std::invalid_argument("unsupported test KV storage");
}

std::vector<std::uint16_t> patterned_bits(std::size_t count, std::uint32_t seed);

std::size_t full_input_index(int d, int head, int token, int kv_heads) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kFullHeadDim) *
               (static_cast<std::size_t>(head) +
                static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(token));
}

std::size_t full_cache_index(int leading_extent, int leading, int head, int position,
                             int physical_page, int kv_heads) {
    return static_cast<std::size_t>(leading) +
           static_cast<std::size_t>(leading_extent) *
               (static_cast<std::size_t>(position % kPage) +
                static_cast<std::size_t>(kPage) *
                    (static_cast<std::size_t>(head) +
                     static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(physical_page)));
}

std::uint16_t f32_to_f16_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp  = (bits >> 23) & 0xffu;
    std::uint32_t mantissa   = bits & 0x007fffffu;
    if (exp == 0xffu) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0 ? 0x7c00u : 0x7e00u));
    }

    const int half_exp = static_cast<int>(exp) - 127 + 15;
    if (half_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (half_exp <= 0) {
        if (half_exp < -10) return static_cast<std::uint16_t>(sign);
        mantissa |= 0x00800000u;
        const int shift             = 14 - half_exp;
        std::uint32_t half_mantissa = mantissa >> shift;
        const std::uint32_t halfway = 1u << (shift - 1);
        const std::uint32_t tail    = mantissa & ((1u << shift) - 1u);
        if (tail > halfway || (tail == halfway && (half_mantissa & 1u) != 0u)) ++half_mantissa;
        return static_cast<std::uint16_t>(sign | half_mantissa);
    }

    std::uint32_t half_mantissa = mantissa >> 13;
    const std::uint32_t tail    = mantissa & 0x1fffu;
    std::uint32_t rounded_exp   = static_cast<std::uint32_t>(half_exp);
    if (tail > 0x1000u || (tail == 0x1000u && (half_mantissa & 1u) != 0u)) {
        ++half_mantissa;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            ++rounded_exp;
            if (rounded_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<std::uint16_t>(sign | (rounded_exp << 10) | half_mantissa);
}

float f16_bits_to_f32(std::uint16_t bits) {
    const bool negative = (bits & 0x8000u) != 0;
    const int exp       = (bits >> 10) & 0x1f;
    const int mantissa  = bits & 0x03ff;
    float magnitude     = 0.0f;
    if (exp == 0) {
        magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exp == 31) {
        magnitude = mantissa == 0 ? std::numeric_limits<float>::infinity()
                                  : std::numeric_limits<float>::quiet_NaN();
    } else {
        magnitude = std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f, exp - 15);
    }
    return negative ? -magnitude : magnitude;
}

// The BF16 V plane's f16 store: finite values saturate to the f16 range, NaN and infinities pass.
std::uint16_t bf16_bits_to_f16_bits(std::uint16_t bits) {
    const float value = bf16_to_f32(bits);
    return f32_to_f16_bits(std::isfinite(value) ? std::clamp(value, -65504.0f, 65504.0f) : value);
}

std::int32_t round_even_to_i32(float value) {
    const float lower_f  = std::floor(value);
    const float fraction = value - lower_f;
    const auto lower     = static_cast<std::int32_t>(lower_f);
    if (fraction < 0.5f) return lower;
    if (fraction > 0.5f) return lower + 1;
    return (lower & 1) == 0 ? lower : lower + 1;
}

float decode_e4m3fn_positive(std::uint8_t code) {
    const int exponent = (code >> 3) & 0x0f;
    const int mantissa = code & 0x07;
    if (exponent == 0) return std::ldexp(static_cast<float>(mantissa), -9);
    return std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
}

std::uint8_t encode_e4m3fn_rne_satfinite(float value) {
    const bool negative   = std::signbit(value);
    const float magnitude = std::abs(value);
    std::uint8_t selected = 0x7e;
    if (magnitude < 448.0f) {
        for (std::uint8_t upper = 1; upper <= 0x7e; ++upper) {
            const float upper_value = decode_e4m3fn_positive(upper);
            if (upper_value < magnitude) continue;
            const std::uint8_t lower = static_cast<std::uint8_t>(upper - 1);
            const float lower_value  = decode_e4m3fn_positive(lower);
            const float lower_error  = magnitude - lower_value;
            const float upper_error  = upper_value - magnitude;
            selected                 = lower_error < upper_error   ? lower
                                       : upper_error < lower_error ? upper
                                                                   : ((lower & 1U) == 0U ? lower : upper);
            break;
        }
    }
    return static_cast<std::uint8_t>(selected | (negative ? 0x80U : 0U));
}

float decode_e2m1_positive(std::uint8_t code) {
    constexpr std::array<float, 8> values{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return values.at(static_cast<std::size_t>(code & 0x07U));
}

std::uint8_t encode_e2m1_rne_satfinite(float value) {
    const bool negative   = std::signbit(value);
    const float magnitude = std::abs(value);
    std::uint8_t selected = 7;
    if (magnitude < 6.0f) {
        for (std::uint8_t upper = 1; upper <= 7; ++upper) {
            const float upper_value = decode_e2m1_positive(upper);
            if (upper_value < magnitude) continue;
            const std::uint8_t lower = static_cast<std::uint8_t>(upper - 1);
            const float lower_value  = decode_e2m1_positive(lower);
            const float lower_error  = magnitude - lower_value;
            const float upper_error  = upper_value - magnitude;
            selected                 = lower_error < upper_error   ? lower
                                       : upper_error < lower_error ? upper
                                                                   : ((lower & 1U) == 0U ? lower : upper);
            break;
        }
    }
    return static_cast<std::uint8_t>(selected | (negative ? 0x08U : 0U));
}

void normalized_hadamard_d256_host(std::array<float, kFullHeadDim>& values) {
    for (int block = 0; block < 8; ++block) {
        const int block_begin = block * 32;
        for (int stride = 1; stride <= 16; stride <<= 1) {
            for (int base = 0; base < 32; base += 2 * stride) {
                for (int offset = 0; offset < stride; ++offset) {
                    const int low_index  = block_begin + base + offset;
                    const int high_index = low_index + stride;
                    const float low      = values[static_cast<std::size_t>(low_index)];
                    const float high     = values[static_cast<std::size_t>(high_index)];
                    values[static_cast<std::size_t>(low_index)]  = low + high;
                    values[static_cast<std::size_t>(high_index)] = low - high;
                }
            }
        }
    }
    for (int span = 1; span < 8; span <<= 1) {
        for (int base = 0; base < 8; base += 2 * span) {
            for (int offset = 0; offset < span; ++offset) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int low_index  = lane + 32 * (base + offset);
                    const int high_index = lane + 32 * (base + offset + span);
                    const float low      = values[static_cast<std::size_t>(low_index)];
                    const float high     = values[static_cast<std::size_t>(high_index)];
                    values[static_cast<std::size_t>(low_index)]  = low + high;
                    values[static_cast<std::size_t>(high_index)] = low - high;
                }
            }
        }
    }
    for (float& value : values) value *= 0x1p-4f;
}

void set_public_row_from_rotated(std::vector<float>& destination,
                                 std::array<float, kFullHeadDim> rotated, int head, int token,
                                 int kv_heads) {
    // R is its own inverse. Restricting the test vectors to binary fractions keeps the public
    // BF16 representation exact while exercising production FP32 rotation and cache quantization.
    normalized_hadamard_d256_host(rotated);
    for (int d = 0; d < kFullHeadDim; ++d) {
        const auto index   = full_input_index(d, head, token, kv_heads);
        destination[index] = bf16_to_f32(f32_to_bf16(rotated[static_cast<std::size_t>(d)]));
    }
}

std::array<float, kFullHeadDim> nvfp4_codec_rotated_vector() {
    std::array<float, kFullHeadDim> values{};
    const std::array<float, 16> table{
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    std::copy(table.begin(), table.end(), values.begin());
    const std::array<float, 16> ties{
        0.25f,  0.75f,  1.25f,  1.75f,  2.5f,  3.5f,  5.0f,  6.0f,
        -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5.0f, -6.0f,
    };
    std::copy(ties.begin(), ties.end(), values.begin() + kFullNvfp4Group);
    for (int i = 0; i < kFullNvfp4Group; ++i) {
        values[2 * kFullNvfp4Group + i] = table[static_cast<std::size_t>(i)] * std::ldexp(1.0f, -9);
    }
    // raw scale 1.0625 is an E4M3 tie between scale codes 0x38 and 0x39.
    values[3 * kFullNvfp4Group]     = 6.375f;
    values[3 * kFullNvfp4Group + 1] = -3.1875f;
    // raw scale exceeds 448, locking finite scale and E2M1 saturation.
    values[4 * kFullNvfp4Group]     = 3072.0f;
    values[4 * kFullNvfp4Group + 1] = -3072.0f;
    return values;
}

void encode_full_fp8_row(const std::array<float, kFullHeadDim>& values,
                         std::vector<std::uint8_t>& codes, int head, int position,
                         int physical_page, int kv_heads, std::vector<std::uint16_t>& scales) {
    float absmax = 0.0f;
    for (const float value : values) absmax = std::max(absmax, std::abs(value));
    std::uint16_t scale_bits = 0;
    float scale              = 0.0f;
    if (absmax != 0.0f) {
        const float raw_scale = absmax / 448.0f;
        const float bounded   = std::clamp(raw_scale, std::ldexp(1.0f, -24), 65504.0f);
        scale_bits            = f32_to_f16_bits(bounded);
        scale                 = f16_bits_to_f32(scale_bits);
    }
    const float inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
    for (int d = 0; d < kFullHeadDim; ++d) {
        const auto target =
            full_cache_index(kFullHeadDim, d, head, position, physical_page, kv_heads);
        codes[target] =
            scale == 0.0f
                ? 0
                : encode_e4m3fn_rne_satfinite(values[static_cast<std::size_t>(d)] * inverse);
    }
    scales[full_cache_index(kFullFp8Groups, 0, head, position, physical_page, kv_heads)] =
        scale_bits;
}

void encode_full_nvfp4_row(const std::array<float, kFullHeadDim>& values,
                           std::vector<std::uint8_t>& codes, int head, int position,
                           int physical_page, int kv_heads, std::vector<std::uint8_t>& scales) {
    for (int group = 0; group < kFullNvfp4Groups; ++group) {
        const int d0 = group * kFullNvfp4Group;
        float absmax = 0.0f;
        for (int i = 0; i < kFullNvfp4Group; ++i) {
            absmax = std::max(absmax, std::abs(values[static_cast<std::size_t>(d0 + i)]));
        }
        std::uint8_t scale_code = 0;
        float scale             = 0.0f;
        if (absmax != 0.0f) {
            const float raw_scale = absmax / 6.0f;
            const float bounded   = std::clamp(raw_scale, std::ldexp(1.0f, -9), 448.0f);
            scale_code            = encode_e4m3fn_rne_satfinite(bounded);
            scale                 = decode_e4m3fn_positive(scale_code);
        }
        scales[full_cache_index(kFullNvfp4Groups, group, head, position, physical_page, kv_heads)] =
            scale_code;
        for (int pair = 0; pair < kFullNvfp4Group / 2; ++pair) {
            const int low_d  = d0 + 2 * pair;
            const int high_d = low_d + 1;
            const std::uint8_t low =
                scale == 0.0f
                    ? 0
                    : encode_e2m1_rne_satfinite(values[static_cast<std::size_t>(low_d)] / scale);
            const std::uint8_t high =
                scale == 0.0f
                    ? 0
                    : encode_e2m1_rne_satfinite(values[static_cast<std::size_t>(high_d)] / scale);
            const int byte                    = group * (kFullNvfp4Group / 2) + pair;
            codes[full_cache_index(kFullNvfp4CodeBytes, byte, head, position, physical_page,
                                   kv_heads)] = static_cast<std::uint8_t>(low | (high << 4));
        }
    }
}

void encode_full_group(const std::vector<float>& source, std::size_t source_base,
                       std::vector<std::int8_t>& codes, int head, int position, int physical_page,
                       int group, int kv_heads, std::vector<std::uint16_t>& scales) {
    float absmax = 0.0f;
    for (int i = 0; i < kFullGroup; ++i) {
        absmax = std::max(absmax, std::abs(source[source_base + static_cast<std::size_t>(i)]));
    }
    const std::uint16_t scale_bits = f32_to_f16_bits(absmax / 127.0f);
    const float scale              = f16_bits_to_f32(scale_bits);
    const float inverse            = scale == 0.0f ? 0.0f : 1.0f / scale;
    for (int i = 0; i < kFullGroup; ++i) {
        const int code =
            scale == 0.0f
                ? 0
                : std::clamp(round_even_to_i32(source[source_base + static_cast<std::size_t>(i)] *
                                               inverse),
                             -127, 127);
        const auto target = full_cache_index(kFullHeadDim, group * kFullGroup + i, head, position,
                                             physical_page, kv_heads);
        codes[target]     = static_cast<std::int8_t>(code);
    }
    scales[full_cache_index(kFullGroups, group, head, position, physical_page, kv_heads)] =
        scale_bits;
}

int full_append_case(int kv_heads, KvCacheStorage storage, int tokens = 3,
                     bool offset_source = false) {
    const TestCacheLayout layout = test_cache_layout(storage);
    const int first_position     = tokens >= 128 ? 61 : 63;
    const int logical_pages      = (first_position + tokens + kPage - 1) / kPage;
    const int physical_pages     = 2 * logical_pages + 1;
    std::vector<std::int32_t> mapping(static_cast<std::size_t>(logical_pages));
    for (int page = 0; page < logical_pages; ++page) {
        mapping[static_cast<std::size_t>(page)] = 2 * page + 1;
    }
    std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens));
    for (int token = 0; token < tokens; ++token) {
        positions[static_cast<std::size_t>(token)] = first_position + token;
    }
    const std::size_t input_count = static_cast<std::size_t>(kFullHeadDim) * kv_heads * tokens;
    const auto plane_count        = [=](int leading_extent) {
        return static_cast<std::size_t>(leading_extent) * kPage * kv_heads * physical_pages;
    };
    const std::size_t k_code_count  = plane_count(layout.key.code_extent);
    const std::size_t v_code_count  = plane_count(layout.value.code_extent);
    const std::size_t k_scale_count = plane_count(layout.key.scale_extent);
    const std::size_t v_scale_count = plane_count(layout.value.scale_extent);

    std::vector<float> host_k(input_count);
    std::vector<float> host_v(input_count);
    fill_uniform(host_k, 0x13579u + static_cast<std::uint32_t>(kv_heads), -0.75f, 0.75f);
    fill_uniform(host_v, 0x24680u + static_cast<std::uint32_t>(kv_heads), -1.25f, 1.25f);
    round_to_bf16(host_k);
    round_to_bf16(host_v);
    for (int i = 0; i < kFullGroup; ++i) {
        host_k[full_input_index(i, 0, 0, kv_heads)]              = 0.0f;
        host_v[full_input_index(kFullGroup + i, 0, 0, kv_heads)] = 0.0f;
    }
    if (storage == KvCacheStorage::Nvfp4Group16) {
        // The rotation divides an impulse by 16 and the raw group
        // scale divides it by another 6. Cover E4M3 midpoints across
        // the subnormal boundary with exactly representable inputs.
        for (int t = 1; t <= 16 && t < tokens; t++) {
            const float impulse = (static_cast<float>(t) - 0.5f) * 0.1875f;
            for (int d = 0; d < kFullHeadDim; d++)
                host_v[full_input_index(d, 1, t, kv_heads)] = d == 1 ? impulse : 0.f;
        }
        // An impulse transforms to constant groups. Alternating signs exercise
        // both signs of the same represented magnitude.
        for (int d = 0; d < kFullHeadDim; ++d) {
            host_k[full_input_index(d, 1, 0, kv_heads)] = d == 1 ? 24.0f : 0.0f;
        }
    }
    if (storage == KvCacheStorage::Fp8E4M3Row256) {
        for (int d = 0; d < kFullHeadDim; ++d) {
            host_k[full_input_index(d, 0, 0, kv_heads)] = 0.0f;
            host_v[full_input_index(d, 0, 0, kv_heads)] = 0.0f;
        }
        host_v[full_input_index(0, 1, 0, kv_heads)] = 448.0f;
        host_v[full_input_index(1, 1, 0, kv_heads)] = 1.0625f;
        if (tokens > 1) {
            host_v[full_input_index(0, 0, 1, kv_heads)] = std::ldexp(1.0f, -20);
            host_v[full_input_index(0, 1, 1, kv_heads)] = bf16_to_f32(0x7f7fU);
        }
        if (tokens > 2) {
            // With absmax=49, d1/s is exactly an E4M3 midpoint while d1*FP32(1/s) is one
            // FP32 ulp above it. This row locks the codec's ordered reciprocal-multiply semantics.
            for (int d = 0; d < kFullHeadDim; ++d) {
                host_v[full_input_index(d, 0, 2, kv_heads)] = 0.0f;
            }
            host_v[full_input_index(0, 0, 2, kv_heads)] = 49.0f;
            host_v[full_input_index(1, 0, 2, kv_heads)] = 0.0013885498046875f;
        }
    } else if (storage == KvCacheStorage::Nvfp4Group16) {
        for (int d = 0; d < kFullHeadDim; ++d) {
            host_k[full_input_index(d, 0, 0, kv_heads)] = 0.0f;
        }
        auto codec_vector = nvfp4_codec_rotated_vector();
        set_public_row_from_rotated(host_v, codec_vector, 0, 0, kv_heads);
        if (kv_heads > 1) {
            for (float& value : codec_vector) value = -value;
            set_public_row_from_rotated(host_k, codec_vector, 1, 0, kv_heads);
        }
    } else if (storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        for (int d = 0; d < kFullHeadDim; ++d) {
            host_k[full_input_index(d, 0, 0, kv_heads)] = 0.0f;
        }
        auto codec_vector = nvfp4_codec_rotated_vector();
        set_public_row_from_rotated(host_v, codec_vector, 0, 0, kv_heads);
        if (kv_heads > 1) {
            host_k[full_input_index(0, 1, 0, kv_heads)] = 448.0f;
            host_k[full_input_index(1, 1, 0, kv_heads)] = 1.0625f;
        }
    }
    std::vector<std::uint16_t> input_k(input_count);
    std::vector<std::uint16_t> input_v(input_count);
    for (std::size_t i = 0; i < input_count; ++i) {
        input_k[i] = f32_to_bf16(host_k[i]);
        input_v[i] = f32_to_bf16(host_v[i]);
    }

    if (offset_source) {
        input_k.insert(input_k.begin(), 0);
        input_v.insert(input_v.begin(), 0);
    }
    DeviceBuffer d_k         = to_device(input_k);
    DeviceBuffer d_v         = to_device(input_v);
    DeviceBuffer d_positions = to_device(positions);
    DeviceBuffer d_mapping   = to_device(mapping);
    Tensor k(static_cast<std::uint16_t*>(d_k.p) + int(offset_source), DType::BF16,
             {kFullHeadDim, kv_heads, tokens});
    Tensor v(static_cast<std::uint16_t*>(d_v.p) + int(offset_source), DType::BF16,
             {kFullHeadDim, kv_heads, tokens});
    Tensor position_tensor(d_positions.p, DType::I32, {tokens});

    GuardedDeviceBuffer cache_k(k_code_count * dtype_size(layout.key.code_dtype));
    GuardedDeviceBuffer cache_v(v_code_count * dtype_size(layout.value.code_dtype));
    GuardedDeviceBuffer scale_k(
        layout.key.scale_extent == 0 ? 1 : k_scale_count * dtype_size(layout.key.scale_dtype));
    GuardedDeviceBuffer scale_v(
        layout.value.scale_extent == 0 ? 1 : v_scale_count * dtype_size(layout.value.scale_dtype));
    PagedKVLayerView cache{
        .k_pages      = Tensor(cache_k.data(), layout.key.code_dtype,
                               {layout.key.code_extent, kPage, kv_heads, physical_pages}),
        .v_pages      = Tensor(cache_v.data(), layout.value.code_dtype,
                               {layout.value.code_extent, kPage, kv_heads, physical_pages}),
        .block_table  = Tensor(d_mapping.p, DType::I32, {logical_pages}),
        .head_dim     = kFullHeadDim,
        .num_kv_heads = kv_heads,
        .storage      = storage,
    };

    int failures = 0;
    if (storage == KvCacheStorage::BFloat16) {
        auto expected_k = patterned_bits(k_code_count, 0xabcdef01u);
        auto expected_v = patterned_bits(v_code_count, 0x10fedcbau);
        cache_k.copy_from_host(expected_k.data(), expected_k.size() * sizeof(std::uint16_t));
        cache_v.copy_from_host(expected_v.data(), expected_v.size() * sizeof(std::uint16_t));
        for (int token = 0; token < tokens; ++token) {
            const int position = positions[static_cast<std::size_t>(token)];
            const int page     = mapping[static_cast<std::size_t>(position / kPage)];
            for (int head = 0; head < kv_heads; ++head) {
                for (int d = 0; d < kFullHeadDim; ++d) {
                    const auto source = full_input_index(d, head, token, kv_heads);
                    const auto target =
                        full_cache_index(kFullHeadDim, d, head, position, page, kv_heads);
                    expected_k[target] = input_k[source];
                    expected_v[target] = bf16_bits_to_f16_bits(input_v[source]);
                }
            }
        }
        ops::kv_cache_append(k, v, position_tensor, cache, nullptr);
        cuda_synchronize();
        const std::string label = "kv_cache_append full bf16 Hkv=" + std::to_string(kv_heads) +
                                  " T=" + std::to_string(tokens) +
                                  " P=" + std::to_string(first_position);
        failures +=
            verify_exact((label + " k").c_str(),
                         from_device<std::uint16_t>(cache_k.data(), k_code_count), expected_k);
        failures +=
            verify_exact((label + " v").c_str(),
                         from_device<std::uint16_t>(cache_v.data(), v_code_count), expected_v);
    } else if (storage == KvCacheStorage::Int8Group64) {
        std::vector<std::int8_t> expected_k(k_code_count, static_cast<std::int8_t>(0x55));
        std::vector<std::int8_t> expected_v(v_code_count, static_cast<std::int8_t>(0xaa));
        auto expected_scale_k = patterned_bits(k_scale_count, 0x01234567u);
        auto expected_scale_v = patterned_bits(v_scale_count, 0x89abcdefu);
        cache_k.copy_from_host(expected_k.data(), expected_k.size());
        cache_v.copy_from_host(expected_v.data(), expected_v.size());
        scale_k.copy_from_host(expected_scale_k.data(),
                               expected_scale_k.size() * sizeof(std::uint16_t));
        scale_v.copy_from_host(expected_scale_v.data(),
                               expected_scale_v.size() * sizeof(std::uint16_t));
        cache.k_scale_pages =
            Tensor(scale_k.data(), DType::FP16, {kFullGroups, kPage, kv_heads, physical_pages});
        cache.v_scale_pages =
            Tensor(scale_v.data(), DType::FP16, {kFullGroups, kPage, kv_heads, physical_pages});
        for (int token = 0; token < tokens; ++token) {
            const int position = positions[static_cast<std::size_t>(token)];
            const int page     = mapping[static_cast<std::size_t>(position / kPage)];
            for (int head = 0; head < kv_heads; ++head) {
                for (int group = 0; group < kFullGroups; ++group) {
                    const auto source = full_input_index(group * kFullGroup, head, token, kv_heads);
                    encode_full_group(host_v, source, expected_v, head, position, page, group,
                                      kv_heads, expected_scale_v);
                }
            }
        }
        ops::kv_cache_append(k, v, position_tensor, cache, nullptr);
        cuda_synchronize();
        const std::string label = "kv_cache_append full int8-g64 Hkv=" + std::to_string(kv_heads) +
                                  " T=" + std::to_string(tokens) +
                                  " P=" + std::to_string(first_position);
        failures +=
            verify_exact((label + " v codes").c_str(),
                         from_device<std::int8_t>(cache_v.data(), v_code_count), expected_v);
        failures += verify_exact((label + " v scales").c_str(),
                                 from_device<std::uint16_t>(scale_v.data(), v_scale_count),
                                 expected_scale_v);
        failures += scale_k.verify_guards((label + " k scale guards").c_str());
        failures += scale_v.verify_guards((label + " v scale guards").c_str());
    } else if (storage == KvCacheStorage::Fp8E4M3Row256) {
        std::vector<std::uint8_t> expected_k(k_code_count, 0x55U);
        std::vector<std::uint8_t> expected_v(v_code_count, 0xaaU);
        auto expected_scale_k = patterned_bits(k_scale_count, 0x01234567u);
        auto expected_scale_v = patterned_bits(v_scale_count, 0x89abcdefu);
        cache_k.copy_from_host(expected_k.data(), expected_k.size());
        cache_v.copy_from_host(expected_v.data(), expected_v.size());
        scale_k.copy_from_host(expected_scale_k.data(),
                               expected_scale_k.size() * sizeof(std::uint16_t));
        scale_v.copy_from_host(expected_scale_v.data(),
                               expected_scale_v.size() * sizeof(std::uint16_t));
        cache.k_scale_pages =
            Tensor(scale_k.data(), DType::FP16, {kFullFp8Groups, kPage, kv_heads, physical_pages});
        cache.v_scale_pages =
            Tensor(scale_v.data(), DType::FP16, {kFullFp8Groups, kPage, kv_heads, physical_pages});
        for (int token = 0; token < tokens; ++token) {
            const int position = positions[static_cast<std::size_t>(token)];
            const int page     = mapping[static_cast<std::size_t>(position / kPage)];
            for (int head = 0; head < kv_heads; ++head) {
                std::array<float, kFullHeadDim> k_row{};
                std::array<float, kFullHeadDim> v_row{};
                for (int d = 0; d < kFullHeadDim; ++d) {
                    const auto source                  = full_input_index(d, head, token, kv_heads);
                    k_row[static_cast<std::size_t>(d)] = host_k[source];
                    v_row[static_cast<std::size_t>(d)] = host_v[source];
                }
                normalized_hadamard_d256_host(k_row);
                encode_full_fp8_row(k_row, expected_k, head, position, page, kv_heads,
                                    expected_scale_k);
                encode_full_fp8_row(v_row, expected_v, head, position, page, kv_heads,
                                    expected_scale_v);
            }
        }
        ops::kv_cache_append(k, v, position_tensor, cache, nullptr);
        cuda_synchronize();
        const std::string label =
            "kv_cache_append full fp8-row256 Hkv=" + std::to_string(kv_heads) +
            " T=" + std::to_string(tokens) + " P=" + std::to_string(first_position);
        failures +=
            verify_exact((label + " k codes").c_str(),
                         from_device<std::uint8_t>(cache_k.data(), k_code_count), expected_k);
        failures +=
            verify_exact((label + " v codes").c_str(),
                         from_device<std::uint8_t>(cache_v.data(), v_code_count), expected_v);
        failures += verify_exact((label + " k scales").c_str(),
                                 from_device<std::uint16_t>(scale_k.data(), k_scale_count),
                                 expected_scale_k);
        failures += verify_exact((label + " v scales").c_str(),
                                 from_device<std::uint16_t>(scale_v.data(), v_scale_count),
                                 expected_scale_v);
        failures += scale_k.verify_guards((label + " k scale guards").c_str());
        failures += scale_v.verify_guards((label + " v scale guards").c_str());
    } else if (storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        std::vector<std::uint8_t> expected_k(k_code_count, 0x55U);
        std::vector<std::uint8_t> expected_v(v_code_count, 0xaaU);
        auto expected_scale_k = patterned_bits(k_scale_count, 0x01234567u);
        std::vector<std::uint8_t> expected_scale_v(v_scale_count, 0x42U);
        cache_k.copy_from_host(expected_k.data(), expected_k.size());
        cache_v.copy_from_host(expected_v.data(), expected_v.size());
        scale_k.copy_from_host(expected_scale_k.data(),
                               expected_scale_k.size() * sizeof(std::uint16_t));
        scale_v.copy_from_host(expected_scale_v.data(), expected_scale_v.size());
        cache.k_scale_pages =
            Tensor(scale_k.data(), DType::FP16, {kFullFp8Groups, kPage, kv_heads, physical_pages});
        cache.v_scale_pages =
            Tensor(scale_v.data(), DType::U8, {kFullNvfp4Groups, kPage, kv_heads, physical_pages});
        for (int token = 0; token < tokens; ++token) {
            const int position = positions[static_cast<std::size_t>(token)];
            const int page     = mapping[static_cast<std::size_t>(position / kPage)];
            for (int head = 0; head < kv_heads; ++head) {
                std::array<float, kFullHeadDim> k_row{};
                std::array<float, kFullHeadDim> v_row{};
                for (int d = 0; d < kFullHeadDim; ++d) {
                    const auto source                  = full_input_index(d, head, token, kv_heads);
                    k_row[static_cast<std::size_t>(d)] = host_k[source];
                    v_row[static_cast<std::size_t>(d)] = host_v[source];
                }
                normalized_hadamard_d256_host(k_row);
                normalized_hadamard_d256_host(v_row);
                encode_full_fp8_row(k_row, expected_k, head, position, page, kv_heads,
                                    expected_scale_k);
                encode_full_nvfp4_row(v_row, expected_v, head, position, page, kv_heads,
                                      expected_scale_v);
            }
        }
        ops::kv_cache_append(k, v, position_tensor, cache, nullptr);
        cuda_synchronize();
        const std::string label = "kv_cache_append full k8v4 Hkv=" + std::to_string(kv_heads) +
                                  " T=" + std::to_string(tokens) +
                                  " P=" + std::to_string(first_position);
        failures +=
            verify_exact((label + " k codes").c_str(),
                         from_device<std::uint8_t>(cache_k.data(), k_code_count), expected_k);
        failures +=
            verify_exact((label + " v codes").c_str(),
                         from_device<std::uint8_t>(cache_v.data(), v_code_count), expected_v);
        failures += verify_exact((label + " k scales").c_str(),
                                 from_device<std::uint16_t>(scale_k.data(), k_scale_count),
                                 expected_scale_k);
        failures += verify_exact((label + " v scales").c_str(),
                                 from_device<std::uint8_t>(scale_v.data(), v_scale_count),
                                 expected_scale_v);
        failures += scale_k.verify_guards((label + " k scale guards").c_str());
        failures += scale_v.verify_guards((label + " v scale guards").c_str());
    } else {
        std::vector<std::uint8_t> expected_k(k_code_count, 0x55U);
        std::vector<std::uint8_t> expected_v(v_code_count, 0xaaU);
        std::vector<std::uint8_t> expected_scale_k(k_scale_count, 0x31U);
        std::vector<std::uint8_t> expected_scale_v(v_scale_count, 0x42U);
        cache_k.copy_from_host(expected_k.data(), expected_k.size());
        cache_v.copy_from_host(expected_v.data(), expected_v.size());
        scale_k.copy_from_host(expected_scale_k.data(), expected_scale_k.size());
        scale_v.copy_from_host(expected_scale_v.data(), expected_scale_v.size());
        cache.k_scale_pages =
            Tensor(scale_k.data(), DType::U8, {kFullNvfp4Groups, kPage, kv_heads, physical_pages});
        cache.v_scale_pages =
            Tensor(scale_v.data(), DType::U8, {kFullNvfp4Groups, kPage, kv_heads, physical_pages});
        for (int token = 0; token < tokens; ++token) {
            const int position = positions[static_cast<std::size_t>(token)];
            const int page     = mapping[static_cast<std::size_t>(position / kPage)];
            for (int head = 0; head < kv_heads; ++head) {
                std::array<float, kFullHeadDim> k_row{};
                std::array<float, kFullHeadDim> v_row{};
                for (int d = 0; d < kFullHeadDim; ++d) {
                    const auto source                  = full_input_index(d, head, token, kv_heads);
                    k_row[static_cast<std::size_t>(d)] = host_k[source];
                    v_row[static_cast<std::size_t>(d)] = host_v[source];
                }
                normalized_hadamard_d256_host(k_row);
                normalized_hadamard_d256_host(v_row);
                encode_full_nvfp4_row(k_row, expected_k, head, position, page, kv_heads,
                                      expected_scale_k);
                encode_full_nvfp4_row(v_row, expected_v, head, position, page, kv_heads,
                                      expected_scale_v);
            }
        }
        ops::kv_cache_append(k, v, position_tensor, cache, nullptr);
        cuda_synchronize();
        const std::string label = "kv_cache_append full nvfp4-g16 Hkv=" + std::to_string(kv_heads) +
                                  " T=" + std::to_string(tokens) +
                                  " P=" + std::to_string(first_position);
        failures +=
            verify_exact((label + " k codes").c_str(),
                         from_device<std::uint8_t>(cache_k.data(), k_code_count), expected_k);
        failures +=
            verify_exact((label + " v codes").c_str(),
                         from_device<std::uint8_t>(cache_v.data(), v_code_count), expected_v);
        failures += verify_exact((label + " k scales").c_str(),
                                 from_device<std::uint8_t>(scale_k.data(), k_scale_count),
                                 expected_scale_k);
        failures += verify_exact((label + " v scales").c_str(),
                                 from_device<std::uint8_t>(scale_v.data(), v_scale_count),
                                 expected_scale_v);
        failures += scale_k.verify_guards((label + " k scale guards").c_str());
        failures += scale_v.verify_guards((label + " v scale guards").c_str());
    }
    const std::string label = "kv_cache_append full Hkv=" + std::to_string(kv_heads) +
                              " T=" + std::to_string(tokens) +
                              " P=" + std::to_string(first_position);
    failures += verify_exact((label + " input k unchanged").c_str(),
                             from_device<std::uint16_t>(d_k, input_k.size()), input_k);
    failures += verify_exact((label + " input v unchanged").c_str(),
                             from_device<std::uint16_t>(d_v, input_v.size()), input_v);
    failures += verify_exact((label + " positions unchanged").c_str(),
                             from_device<std::int32_t>(d_positions, positions.size()), positions);
    failures += verify_exact((label + " block table unchanged").c_str(),
                             from_device<std::int32_t>(d_mapping, mapping.size()), mapping);
    failures += cache_k.verify_guards((label + " k guards").c_str());
    failures += cache_v.verify_guards((label + " v guards").c_str());
    return failures;
}

std::size_t input_index(int d, int head, int token) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(head) +
                static_cast<std::size_t>(kKVHeads) * static_cast<std::size_t>(token));
}

std::size_t cyclic_cache_index(int d, int head, int slot, int capacity) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(slot) +
                static_cast<std::size_t>(capacity) * static_cast<std::size_t>(head));
}

std::size_t paged_cache_index(int d, int head, int position,
                              const std::vector<std::int32_t>& mapping) {
    const int physical_page = mapping.at(static_cast<std::size_t>(position / kPage));
    const int page_offset   = position % kPage;
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(page_offset) +
                static_cast<std::size_t>(kPage) *
                    (static_cast<std::size_t>(physical_page) +
                     static_cast<std::size_t>(kPhysicalPages) * static_cast<std::size_t>(head)));
}

std::vector<std::uint16_t> patterned_bits(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> bits(count);
    std::uint32_t state = seed;
    for (auto& bit : bits) {
        state = state * 1664525u + 1013904223u;
        bit   = static_cast<std::uint16_t>(state >> 16);
    }
    return bits;
}

std::vector<std::uint16_t> finite_patterned_bf16_bits(std::size_t count, std::uint32_t seed) {
    auto bits = patterned_bits(count, seed);
    for (auto& value : bits) {
        if ((value & 0x7f80u) == 0x7f80u) { value ^= 0x0080u; }
    }
    return bits;
}

void append_oracle(std::vector<std::uint16_t>& cache_k, std::vector<std::uint16_t>& cache_v,
                   const std::vector<std::uint16_t>& input_k,
                   const std::vector<std::uint16_t>& input_v,
                   const std::vector<std::int32_t>& positions, int commit_count, bool cyclic,
                   const std::vector<std::int32_t>& mapping, int cyclic_capacity = 0) {
    for (int token = 0; token < commit_count; ++token) {
        const int position = positions[static_cast<std::size_t>(token)];
        const int slot     = cyclic ? position % cyclic_capacity : 0;
        for (int head = 0; head < kKVHeads; ++head) {
            for (int d = 0; d < kHeadDim; ++d) {
                const auto src = input_index(d, head, token);
                const auto dst = cyclic ? cyclic_cache_index(d, head, slot, cyclic_capacity)
                                        : paged_cache_index(d, head, position, mapping);
                cache_k[dst]   = input_k[src];
                cache_v[dst]   = bf16_bits_to_f16_bits(input_v[src]);
            }
        }
    }
}

PagedKVBatchLayerView paged_view(GuardedDeviceBuffer& k, GuardedDeviceBuffer& v,
                                 DeviceBuffer& block_table, int table_rows = 1) {
    return {
        .k_pages      = Tensor(k.data(), DType::BF16, {kHeadDim, kPage, kPhysicalPages, kKVHeads}),
        .v_pages      = Tensor(v.data(), DType::FP16, {kHeadDim, kPage, kPhysicalPages, kKVHeads}),
        .block_tables = Tensor(block_table.p, DType::I32, {kLogicalPages, table_rows}),
        .head_dim     = kHeadDim,
        .num_kv_heads = kKVHeads,
        .storage      = KvCacheStorage::BFloat16,
    };
}

CyclicKVCacheLayerView cyclic_view(GuardedDeviceBuffer& k, GuardedDeviceBuffer& v, int capacity,
                                   int lane_capacity = 1) {
    return {
        .k        = Tensor(k.data(), DType::BF16, {kHeadDim, capacity, kKVHeads, lane_capacity}),
        .v        = Tensor(v.data(), DType::FP16, {kHeadDim, capacity, kKVHeads, lane_capacity}),
        .capacity = static_cast<std::uint32_t>(capacity),
        .padded_capacity = static_cast<std::uint32_t>(capacity),
        .num_kv_heads    = kKVHeads,
        .head_dim        = kHeadDim,
        .lane_capacity   = lane_capacity,
    };
}

// A pitched pair from a packed projection. The rows cross both page and ring boundaries.
int run_projected_layers(int d) {
    constexpr int width = 4, padded = kDFlash2Window + 8;
    const int h      = kKVHeads * d;
    const int stride = 4 * h;
    std::vector<std::uint16_t> packed(width * stride);
    for (int i = 0; i < width * stride; ++i) {
        packed[i] = f32_to_bf16(float((i * 13) % 109 - 54) / 32.f);
    }
    auto data = to_device(packed);
    auto gain = to_device(std::vector<std::uint16_t>(d, f32_to_bf16(1.f)));
    auto freq = to_device(std::vector<float>(d / 2, 0.125f));
    auto p = to_device<std::int32_t>({62, 63, 64, 65}), count = to_device<std::int32_t>({3});
    auto lane = to_device<std::int32_t>({0}), row = to_device<std::int32_t>({1});
    auto table = to_device<std::int32_t>({0, 1, 2, 4, 3, 5});
    const Tensor x(data.p, DType::BF16, {stride, width});
    const Tensor positions(p.p, DType::I32, {width}), n(count.p, DType::I32, {1});
    const Tensor slots(lane.p, DType::I32, {1}), rows(row.p, DType::I32, {1});
    const auto source = [&](int i) {
        return ops::KVCachePrefixProjection{x.slice(0, 2 * i * h, h),
                                            x.slice(0, (2 * i + 1) * h, h),
                                            {},
                                            {},
                                            Tensor(gain.p, DType::BF16, {d}),
                                            Tensor(freq.p, DType::FP32, {d / 2}),
                                            1.e-6f,
                                            i == 0 ? 1.f : 0.75f};
    };
    const int ring = h * padded, pages = h * kPage * kPhysicalPages;
    GuardedDeviceBuffer cache(4 * (ring + pages));
    auto* a = static_cast<std::uint16_t*>(cache.data());
    CyclicKVCacheLayerView local{.k = Tensor(a, DType::BF16, {d, padded, kKVHeads, 1}),
                                 .v = Tensor(a + ring, DType::FP16, {d, padded, kKVHeads, 1}),
                                 .capacity        = kDFlash2Window,
                                 .padded_capacity = padded,
                                 .num_kv_heads    = kKVHeads,
                                 .head_dim        = d,
                                 .lane_capacity   = 1};
    PagedKVBatchLayerView full{
        .k_pages = Tensor(a + 2 * ring, DType::BF16, {d, kPage, kPhysicalPages, kKVHeads}),
        .v_pages = Tensor(a + 2 * ring + pages, DType::FP16, {d, kPage, kPhysicalPages, kKVHeads}),
        .block_tables = Tensor(table.p, DType::I32, {kLogicalPages, 2}),
        .head_dim     = d,
        .num_kv_heads = kKVHeads,
        .storage      = KvCacheStorage::BFloat16};
    ops::kv_cache_append_prefix(source(0), positions, n, slots, {0, width}, local, nullptr);
    ops::kv_cache_append_prefix(source(1), positions, n, rows, {0, width}, full, nullptr);
    cuda_synchronize();
    const auto read     = [&] { return from_device<std::uint16_t>(a, 2 * (ring + pages)); };
    const auto expected = read();
    cache.fill(0xa5);
    std::array<ops::KVCachePrefixLayer, 2> group{{{source(0), local}, {source(1), full}}};
    const auto append = [&] {
        ops::kv_cache_append_prefix(group, positions, n, slots, rows, {0, width}, nullptr);
    };
    append();
    cuda_synchronize();
    int failures           = verify_exact("mixed projected layers", read(), expected);
    group[1].source.k_norm = {};
    try {
        append();
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures + cache.verify_guards("mixed projected layers");
}

int run_projected_prefix(int d, bool cyclic, bool bias) {
    constexpr int width = 5, batch = 2, padded = kDFlash2Window + 8;
    const int h            = kKVHeads * d;
    const int stride       = 3 * h;
    const int pitch        = cyclic ? padded : kPhysicalPages;
    const std::size_t size = std::size_t(h) * pitch * (cyclic ? batch : kPage);
    const std::vector<std::int32_t> selectors{1, 0}, counts{5, 2}, pages{2, 0, 1, 4, 5, 3};
    std::vector<std::int32_t> positions(width * batch);
    for (int i = 0; i < width * batch; ++i) positions[i] = (cyclic ? kDFlash2Window - 2 : 62) + i;
    std::vector<std::uint16_t> packed(stride * width * batch), shifts(h), gain(d);
    std::vector<float> freq(d / 2);
    for (int i = 0; i < stride * width * batch; ++i)
        packed[i] = f32_to_bf16(float((i * 13) % 371 - 185) / 64.f);
    packed[2 * h] = f32_to_bf16(1.e6f);
    for (int i = 0; i < h; ++i) shifts[i] = f32_to_bf16(float(i % 11 - 5) / 256.f);
    for (int i = 0; i < d; ++i) gain[i] = f32_to_bf16(0.75f + float(i % 7) / 8.f);
    for (int i = 0; i < d / 2; ++i) freq[i] = std::pow(1.e7f, -2.f * i / d);

    auto data = to_device(packed), shift = to_device(shifts), weight = to_device(gain);
    auto inv = to_device(freq), pos = to_device(positions), n = to_device(counts);
    auto lanes = to_device(selectors), table = to_device(pages);
    GuardedDeviceBuffer k(2 * size), v(2 * size);
    Tensor input(data.p, DType::BF16, {stride, width * batch});
    Tensor offsets = bias ? Tensor(shift.p, DType::BF16, {h}) : Tensor{};
    const ops::KVCachePrefixProjection src{input.slice(0, h, h),
                                           input.slice(0, 2 * h, h),
                                           offsets,
                                           offsets,
                                           Tensor(weight.p, DType::BF16, {d}),
                                           Tensor(inv.p, DType::FP32, {d / 2}),
                                           1.e-6f,
                                           1.125f};
    const Tensor p(pos.p, DType::I32, {width, batch}), c(n.p, DType::I32, {batch});
    const Tensor l(lanes.p, DType::I32, {batch});
    const auto append = [&](const ops::KVCachePrefixProjection& source) {
        if (cyclic) {
            CyclicKVCacheLayerView cache{
                .k               = Tensor(k.data(), DType::BF16, {d, padded, kKVHeads, batch}),
                .v               = Tensor(v.data(), DType::FP16, {d, padded, kKVHeads, batch}),
                .capacity        = kDFlash2Window,
                .padded_capacity = padded,
                .num_kv_heads    = kKVHeads,
                .head_dim        = d,
                .lane_capacity   = batch};
            ops::kv_cache_append_prefix(source, p, c, l, {0, width}, cache, nullptr);
        } else {
            PagedKVBatchLayerView cache{
                .k_pages      = Tensor(k.data(), DType::BF16, {d, kPage, pitch, kKVHeads}),
                .v_pages      = Tensor(v.data(), DType::FP16, {d, kPage, pitch, kKVHeads}),
                .block_tables = Tensor(table.p, DType::I32, {kLogicalPages, batch}),
                .head_dim     = d,
                .num_kv_heads = kKVHeads,
                .storage      = KvCacheStorage::BFloat16};
            ops::kv_cache_append_prefix(source, p, c, l, {0, width}, cache, nullptr);
        }
    };
    append(src);
    cuda_synchronize();
    const auto got = from_device<std::uint16_t>(k.data(), size);
    std::vector<std::uint16_t> expected_v(size, 0xa5a5);
    std::vector<bool> live(size);
    std::vector<double> x(d);
    int failures = 0;
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < counts[b]; ++j) {
            const int t = b * width + j, at = positions[t], lane = selectors[b];
            for (int head = 0; head < kKVHeads; ++head) {
                const int row =
                    cyclic ? (lane * kKVHeads + head) * padded + at % kDFlash2Window
                           : (head * pitch + pages[lane * kLogicalPages + at / kPage]) * kPage +
                                 at % kPage;
                double sum = 0;
                for (int i = 0; i < d; ++i) {
                    const int f        = head * d + i;
                    const float offset = bias ? bf16_to_f32(shifts[f]) : 0.f;
                    x[i]               = double(bf16_to_f32(packed[t * stride + h + f])) + offset;
                    sum += x[i] * x[i];
                    const float value       = bf16_to_f32(packed[t * stride + 2 * h + f]) + offset;
                    expected_v[row * d + i] = bf16_bits_to_f16_bits(f32_to_bf16(value));
                    live[row * d + i]       = true;
                }
                const double scale = 1. / std::sqrt(sum / d + src.eps);
                for (int i = 0; i < d; ++i) x[i] *= scale * bf16_to_f32(gain[i]);
                for (int i = 0; i < d; ++i) {
                    const double angle = double(at) * freq[i % (d / 2)];
                    const double ref   = src.rotary_scale *
                                       (x[i] * std::cos(angle) +
                                        (i < d / 2 ? -1. : 1.) * x[i ^ (d / 2)] * std::sin(angle));
                    const double error = std::abs(bf16_to_f32(got[row * d + i]) - ref);
                    if (!(error <= .008 * std::abs(ref) + .006)) ++failures;
                }
            }
        }
    for (std::size_t i = 0; i < size; ++i)
        if (!live[i] && got[i] != 0xa5a5) ++failures;
    failures += verify_exact("projected V", from_device<std::uint16_t>(v.data(), size), expected_v);
    failures += k.verify_guards("projected K") + v.verify_guards("projected V");
    auto bad   = src;
    bad.k_norm = bad.k_norm.slice(0, 0, d - 1);
    try {
        append(bad);
        ++failures;
    } catch (const std::invalid_argument&) {}
    if (failures) std::cerr << "projected prefix D=" << d << " cyclic=" << cyclic << " failed\\n";
    return failures;
}

// Compare every byte, including disabled lanes, wrapped slots and padded rows, against
// the three public calls. Both BF16 boundaries matter at non-unit gains.
int run_projected_draft_ring(int capacity) {
    constexpr int d = 128, h = d * kKVHeads, width = 7, batch = 2, columns = width * batch;
    const int pitch = capacity + 8;
    const int cells = h * pitch * batch;
    std::vector<std::uint16_t> x(h * columns), v(h * columns), w(d);
    std::vector<std::int32_t> pos(columns);
    for (int i = 0; i < columns; ++i) pos[i] = 64 * capacity - 2 + i;
    for (int i = 0; i < h * columns; ++i) {
        x[i] = f32_to_bf16(float((i * 37) % 509 - 254) / 64.f);
        v[i] = f32_to_bf16(float((i * 17) % 193 - 96) / 16.f);
    }
    for (int i = 0; i < d; ++i) w[i] = f32_to_bf16(float(i % 31 - 8) / 8.f);
    v[0]     = f32_to_bf16(1.e6f);
    v[1]     = f32_to_bf16(-1.e6f);
    auto raw = to_device(x), values = to_device(v), gain = to_device(w);
    auto positions = to_device(pos), counts = to_device<std::int32_t>({5, 0});
    auto lanes = to_device<std::int32_t>({1, 0});
    const Tensor p(positions.p, DType::I32, {width, batch});
    const Tensor n(counts.p, DType::I32, {batch}), slots(lanes.p, DType::I32, {batch});
    using Transform = ops::KVCachePrefixProjection::Transform;
    const ops::KVCachePrefixProjection src{Tensor(raw.p, DType::BF16, {h, columns}),
                                           Tensor(values.p, DType::BF16, {h, columns}),
                                           {},
                                           {},
                                           Tensor(gain.p, DType::BF16, {d}),
                                           {},
                                           1.e-6f,
                                           1.f,
                                           Transform::DraftRope};
    GuardedDeviceBuffer cache(4 * cells), key(2 * h * columns);
    auto* out = static_cast<std::uint16_t*>(cache.data());
    const CyclicKVCacheLayerView ring{
        .k               = Tensor(out, DType::BF16, {d, pitch, kKVHeads, batch}),
        .v               = Tensor(out + cells, DType::FP16, {d, pitch, kKVHeads, batch}),
        .capacity        = static_cast<std::uint32_t>(capacity),
        .padded_capacity = static_cast<std::uint32_t>(pitch),
        .num_kv_heads    = kKVHeads,
        .head_dim        = d,
        .lane_capacity   = batch};
    DeviceContext device;
    auto reference = Tensor(key.data(), DType::BF16, {d, kKVHeads, columns});
    ops::rmsnorm(src.k.view({d, kKVHeads, columns}), src.k_norm, src.eps, false, reference,
                 device.stream);
    ops::rope(p.view({columns}), d, 1.e7f, reference, device.execution_view());
    cuda_synchronize(device.stream);
    auto append = [&](const ops::KVCachePrefixProjection& source) {
        ops::kv_cache_append_prefix(source, p, n, slots, {0, width}, ring, device.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(device.stream, [&] { append(src); });
    graph.instantiate(definition);
    const auto read = [&] { return from_device<std::uint16_t>(out, 2 * cells); };
    int failures    = 0;
    for (int phase = 0; phase < 2; ++phase) {
        if (phase) {
            const std::int32_t update[]{1, width};
            CUDA_CHECK(cudaMemcpyAsync(counts.p, update, sizeof(update), cudaMemcpyHostToDevice,
                                       device.stream));
            cuda_synchronize(device.stream);
        }
        cache.fill(0xa5);
        cuda_synchronize();
        ops::kv_cache_append_prefix(reference.view({d, kKVHeads, width, batch}),
                                    src.v.view({d, kKVHeads, width, batch}), p, n, slots,
                                    {0, width}, ring, device.stream);
        cuda_synchronize(device.stream);
        const auto expected = read();
        cache.fill(0xa5);
        cuda_synchronize();
        graph.launch(device.stream);
        cuda_synchronize(device.stream);
        failures += verify_exact("projected DFlash2 ring", read(), expected);
        failures += cache.verify_guards("projected DFlash2 ring");
    }
    for (int i = 0; i < 3; ++i) {
        auto bad = src;
        if (i == 0) bad.transform = Transform::DraftFold;
        if (i == 1) bad.k_bias = src.k;
        if (i == 2) bad.rotary_scale = 2.f;
        try {
            append(bad);
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    return failures;
}

// Unit-magnitude keys and exact gain leave the normalized BF16 bits unchanged.
// Check FOLD and rotating keys plus zero and underflow scales in both layouts.
int run_projected_int8(bool cyclic, bool rotate) {
    constexpr int d = 128, h = 8 * d, width = 3, padded = kDFlash2Window + 8;
    constexpr int row_bytes = cyclic_kv_int8_row_bytes(d);
    const int pitch         = cyclic ? padded : kPhysicalPages;
    const int rows          = kKVHeads * pitch * (cyclic ? 1 : kPage);
    const int bytes         = rows * row_bytes * (cyclic ? 2 : 1);
    const int start         = cyclic ? kDFlash2Window - 1 : kPage - 1;
    const std::vector<std::int32_t> pages{0, 1, 2, 4, 3, 5};
    auto table = to_device(pages);
    auto pos   = to_device<std::int32_t>({start, start + 1, start + 2});
    auto n = to_device<std::int32_t>({2}), lane = to_device<std::int32_t>({1});
    std::vector<std::uint16_t> x(h * width), v(h * width);
    for (int i = 0; i < h * width; ++i) {
        x[i]                  = f32_to_bf16((i % 3) ? 1.f : -1.f);
        const float amplitude = (i / 64) % 5 == 0 ? 0.f : (i / 64) % 5 == 1 ? 1.e-12f : 1.f;
        v[i]                  = f32_to_bf16(amplitude * float((i * 3) % 79 - 39) / 16.f);
    }
    auto key = to_device(x), value = to_device(v);
    auto gain       = to_device(std::vector<std::uint16_t>(d, f32_to_bf16(1.f)));
    using Transform = ops::KVCachePrefixProjection::Transform;
    const ops::KVCachePrefixProjection src{Tensor(key.p, DType::BF16, {h, width}),
                                           Tensor(value.p, DType::BF16, {h, width}),
                                           {},
                                           {},
                                           Tensor(gain.p, DType::BF16, {d}),
                                           {},
                                           1.e-6f,
                                           1.f,
                                           rotate ? Transform::DraftRope : Transform::DraftFold};
    const Tensor positions(pos.p, DType::I32, {width}), counts(n.p, DType::I32, {1}),
        selectors(lane.p, DType::I32, {1});
    GuardedDeviceBuffer kc(bytes), vc(bytes);
    if (cyclic) {
        CyclicKVCacheLayerView cache{
            .k               = Tensor(kc.data(), DType::I8, {row_bytes, pitch, kKVHeads, 2}),
            .v               = Tensor(vc.data(), DType::I8, {row_bytes, pitch, kKVHeads, 2}),
            .capacity        = kDFlash2Window,
            .padded_capacity = padded,
            .num_kv_heads    = kKVHeads,
            .head_dim        = d,
            .lane_capacity   = 2,
            .int8            = true};
        ops::kv_cache_append_prefix(src, positions, counts, selectors, {0, width}, cache, nullptr);
    } else {
        const auto scales = [&](GuardedDeviceBuffer& codes) {
            return Tensor(static_cast<std::uint8_t*>(codes.data()) + rows * d, DType::FP16,
                          {2, kPage, pitch, kKVHeads});
        };
        PagedKVBatchLayerView cache{
            .k_pages       = Tensor(kc.data(), DType::I8, {d, kPage, pitch, kKVHeads}),
            .v_pages       = Tensor(vc.data(), DType::I8, {d, kPage, pitch, kKVHeads}),
            .k_scale_pages = scales(kc),
            .v_scale_pages = scales(vc),
            .block_tables  = Tensor(table.p, DType::I32, {kLogicalPages, 2}),
            .head_dim      = d,
            .num_kv_heads  = kKVHeads,
            .storage       = KvCacheStorage::Int8Group64};
        ops::kv_cache_append_prefix(src, positions, counts, selectors, {0, width}, cache, nullptr);
    }
    cuda_synchronize();
    // RMSNorm of +/-1 with unit gain rounds back to +/-1 before RoPE.
    if (rotate) {
        for (int t = 0; t < 2; ++t) {
            for (int head = 0; head < kKVHeads; ++head) {
                for (int j = 0; j < 64; ++j) {
                    const int i    = t * h + head * d + j;
                    const double a = bf16_to_f32(x[i]), b = bf16_to_f32(x[i + 64]);
                    const double angle = (start + t) * std::pow(1.e7, -double(j) / 64.);
                    x[i]      = f32_to_bf16(float(a * std::cos(angle) - b * std::sin(angle)));
                    x[i + 64] = f32_to_bf16(float(b * std::cos(angle) + a * std::sin(angle)));
                }
            }
        }
    }
    const auto check = [&](const std::vector<std::uint16_t>& data, GuardedDeviceBuffer& device,
                           const char* label) {
        std::vector<std::uint8_t> expected(bytes, 0xa5);
        const int base = cyclic ? rows * row_bytes : 0;
        for (int t = 0; t < 2; ++t)
            for (int head = 0; head < kKVHeads; ++head) {
                const int p = start + t;
                const int row =
                    cyclic ? head * pitch + p % kDFlash2Window
                           : (head * pitch + pages[kLogicalPages + p / kPage]) * kPage + p % kPage;
                for (int g = 0; g < 2; ++g) {
                    const int src_base = t * h + head * d + g * 64;
                    float top          = 0;
                    for (int j = 0; j < 64; ++j)
                        top = std::max(top, std::abs(bf16_to_f32(data[src_base + j])));
                    const auto bits   = f32_to_f16_bits(top / 127.f);
                    const float scale = f16_bits_to_f32(bits);
                    std::memcpy(expected.data() + base + rows * d + (2 * row + g) * 2, &bits, 2);
                    for (int j = 0; j < 64; ++j) {
                        const float y = bf16_to_f32(data[src_base + j]);
                        const int code =
                            scale == 0
                                ? 0
                                : std::clamp(round_even_to_i32(y * (1.f / scale)), -127, 127);
                        expected[base + row * d + g * 64 + j] = static_cast<std::uint8_t>(code);
                    }
                }
            }
        return verify_exact(label, from_device<std::uint8_t>(device.data(), bytes), expected) +
               device.verify_guards(label);
    };
    return check(x, kc, "projected int8 K") + check(v, vc, "projected int8 V");
}

int run_case(int tokens, int commit_count, int first_position, bool cyclic,
             std::vector<std::int32_t> mapping = {}, int min_count = 0,
             int cyclic_capacity = kDFlashWindow) {
    if (!cyclic && mapping.size() != kLogicalPages) {
        throw std::invalid_argument("paged prefix case requires a complete mapping");
    }
    const std::size_t input_count = static_cast<std::size_t>(kHeadDim) * kKVHeads * tokens;
    const std::size_t cache_count = static_cast<std::size_t>(kHeadDim) * kKVHeads *
                                    (cyclic ? cyclic_capacity : kPage * kPhysicalPages);
    const auto host_k = patterned_bits(input_count, 0x10203040u + static_cast<unsigned>(tokens));
    const auto host_v =
        finite_patterned_bf16_bits(input_count, 0x50607080u + static_cast<unsigned>(commit_count));
    const auto initial_k = patterned_bits(cache_count, 0x90a0b0c0u);
    const auto initial_v = patterned_bits(cache_count, 0xd0e0f001u);
    std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens));
    for (int i = 0; i < tokens; ++i) {
        positions[static_cast<std::size_t>(i)] = first_position + i;
    }
    auto expected_k = initial_k;
    auto expected_v = initial_v;
    append_oracle(expected_k, expected_v, host_k, host_v, positions, commit_count, cyclic, mapping,
                  cyclic_capacity);

    DeviceBuffer d_k         = to_device(host_k);
    DeviceBuffer d_v         = to_device(host_v);
    DeviceBuffer d_positions = to_device(positions);
    DeviceBuffer d_count     = to_device<std::int32_t>({commit_count});
    DeviceBuffer d_selector  = to_device<std::int32_t>({0});
    DeviceBuffer d_table     = cyclic ? DeviceBuffer(1) : to_device(mapping);
    GuardedDeviceBuffer cache_k(cache_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer cache_v(cache_count * sizeof(std::uint16_t));
    cache_k.copy_from_host(initial_k.data(), cache_k.bytes());
    cache_v.copy_from_host(initial_v.data(), cache_v.bytes());

    Tensor k(d_k.p, DType::BF16, {kHeadDim, kKVHeads, tokens, 1});
    Tensor v(d_v.p, DType::BF16, {kHeadDim, kKVHeads, tokens, 1});
    Tensor position_tensor(d_positions.p, DType::I32, {tokens, 1});
    Tensor count_tensor(d_count.p, DType::I32, {1});
    Tensor selector_tensor(d_selector.p, DType::I32, {1});
    const ops::KVCacheAppendPrefixExecutionEnvelope envelope{
        .min_count = static_cast<std::uint32_t>(min_count),
        .max_count = static_cast<std::uint32_t>(tokens),
    };
    if (cyclic) {
        ops::kv_cache_append_prefix(k, v, position_tensor, count_tensor, selector_tensor, envelope,
                                    cyclic_view(cache_k, cache_v, cyclic_capacity), nullptr);
    } else {
        ops::kv_cache_append_prefix(k, v, position_tensor, count_tensor, selector_tensor, envelope,
                                    paged_view(cache_k, cache_v, d_table), nullptr);
    }
    cuda_synchronize();

    const std::string label = std::string("kv_cache_append_prefix ") +
                              (cyclic ? "cyclic" : "paged") + " T=" + std::to_string(tokens) +
                              " C=" + std::to_string(commit_count) +
                              " min=" + std::to_string(min_count) +
                              (cyclic ? " capacity=" + std::to_string(cyclic_capacity) : "");
    int failures =
        verify_exact((label + " cache k").c_str(),
                     from_device<std::uint16_t>(cache_k.data(), cache_count), expected_k);
    failures += verify_exact((label + " cache v").c_str(),
                             from_device<std::uint16_t>(cache_v.data(), cache_count), expected_v);
    failures += verify_exact((label + " input k unchanged").c_str(),
                             from_device<std::uint16_t>(d_k, input_count), host_k);
    failures += verify_exact((label + " input v unchanged").c_str(),
                             from_device<std::uint16_t>(d_v, input_count), host_v);
    failures += verify_exact((label + " positions unchanged").c_str(),
                             from_device<std::int32_t>(d_positions, positions.size()), positions);
    failures += verify_exact((label + " count unchanged").c_str(),
                             from_device<std::int32_t>(d_count, 1), {commit_count});
    failures += cache_k.verify_guards((label + " cache k guards").c_str());
    failures += cache_v.verify_guards((label + " cache v guards").c_str());
    return failures;
}

int cyclic_graph_replay_case(int capacity, int tokens) {
    const int first_position      = 2 * capacity - 4;
    const std::size_t input_count = static_cast<std::size_t>(kHeadDim) * kKVHeads * tokens;
    const std::size_t cache_count = static_cast<std::size_t>(kHeadDim) * capacity * kKVHeads;
    const auto host_k             = patterned_bits(input_count, 0x11223344u);
    const auto host_v             = finite_patterned_bf16_bits(input_count, 0x55667788u);
    const auto initial_k          = patterned_bits(cache_count, 0x99aabbccu);
    const auto initial_v          = patterned_bits(cache_count, 0xddeeff01u);
    std::vector<std::int32_t> positions(tokens);
    for (int i = 0; i < tokens; ++i) positions[static_cast<std::size_t>(i)] = first_position + i;

    DeviceBuffer d_k         = to_device(host_k);
    DeviceBuffer d_v         = to_device(host_v);
    DeviceBuffer d_positions = to_device(positions);
    DeviceBuffer d_count     = to_device<std::int32_t>({0});
    DeviceBuffer d_lane      = to_device<std::int32_t>({0});
    GuardedDeviceBuffer cache_k(cache_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer cache_v(cache_count * sizeof(std::uint16_t));
    Tensor k(d_k.p, DType::BF16, {kHeadDim, kKVHeads, tokens, 1});
    Tensor v(d_v.p, DType::BF16, {kHeadDim, kKVHeads, tokens, 1});
    Tensor position_tensor(d_positions.p, DType::I32, {tokens, 1});
    Tensor count_tensor(d_count.p, DType::I32, {1});
    Tensor lane_tensor(d_lane.p, DType::I32, {1});
    auto cache = cyclic_view(cache_k, cache_v, capacity);

    cudaStream_t stream        = nullptr;
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create kv append stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
               "begin kv append capture");
    const ops::KVCacheAppendPrefixExecutionEnvelope envelope{0, static_cast<std::uint32_t>(tokens)};
    ops::kv_cache_append_prefix(k, v, position_tensor, count_tensor, lane_tensor, envelope, cache,
                                stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end kv append capture");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "instantiate kv append graph");

    int failures = 0;
    for (const int commit_count : std::array{0, 7, tokens}) {
        cache_k.copy_from_host(initial_k.data(), cache_k.bytes());
        cache_v.copy_from_host(initial_v.data(), cache_v.bytes());
        d_count.copy_from_host(&commit_count, sizeof(commit_count));
        cuda_check(cudaGraphLaunch(executable, stream), "launch kv append graph");
        cuda_synchronize(stream);

        auto expected_k = initial_k;
        auto expected_v = initial_v;
        append_oracle(expected_k, expected_v, host_k, host_v, positions, commit_count, true, {},
                      capacity);
        const std::string label =
            "kv_cache_append_prefix cyclic graph capacity=" + std::to_string(capacity) +
            " C=" + std::to_string(commit_count);
        failures +=
            verify_exact((label + " cache k").c_str(),
                         from_device<std::uint16_t>(cache_k.data(), cache_count), expected_k);
        failures +=
            verify_exact((label + " cache v").c_str(),
                         from_device<std::uint16_t>(cache_v.data(), cache_count), expected_v);
        failures += verify_exact((label + " count unchanged").c_str(),
                                 from_device<std::int32_t>(d_count, 1), {commit_count});
    }

    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    failures += verify_exact("kv append graph input k unchanged",
                             from_device<std::uint16_t>(d_k, input_count), host_k);
    failures += verify_exact("kv append graph input v unchanged",
                             from_device<std::uint16_t>(d_v, input_count), host_v);
    failures += verify_exact("kv append graph positions unchanged",
                             from_device<std::int32_t>(d_positions, positions.size()), positions);
    failures += cache_k.verify_guards("kv append graph cache k guards");
    failures += cache_v.verify_guards("kv append graph cache v guards");
    return failures;
}

int paged_graph_replay_case() {
    constexpr int tokens          = 16;
    constexpr int first_position  = 60;
    const std::size_t input_count = static_cast<std::size_t>(kHeadDim) * kKVHeads * tokens;
    const std::size_t cache_count =
        static_cast<std::size_t>(kHeadDim) * kPage * kKVHeads * kPhysicalPages;
    const auto host_k    = patterned_bits(input_count, 0x12345678u);
    const auto host_v    = finite_patterned_bf16_bits(input_count, 0x87654321u);
    const auto initial_k = patterned_bits(cache_count, 0xabcdef01u);
    const auto initial_v = patterned_bits(cache_count, 0x10fedcbau);
    std::vector<std::int32_t> positions(tokens);
    for (int i = 0; i < tokens; ++i) positions[static_cast<std::size_t>(i)] = first_position + i;

    DeviceBuffer d_k         = to_device(host_k);
    DeviceBuffer d_v         = to_device(host_v);
    DeviceBuffer d_positions = to_device(positions);
    DeviceBuffer d_count     = to_device<std::int32_t>({0});
    DeviceBuffer d_row       = to_device<std::int32_t>({0});
    DeviceBuffer d_table     = to_device<std::int32_t>({0, 1, 2});
    GuardedDeviceBuffer cache_k(cache_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer cache_v(cache_count * sizeof(std::uint16_t));
    Tensor k(d_k.p, DType::BF16, {kHeadDim, kKVHeads, tokens, 1});
    Tensor v(d_v.p, DType::BF16, {kHeadDim, kKVHeads, tokens, 1});
    Tensor position_tensor(d_positions.p, DType::I32, {tokens, 1});
    Tensor count_tensor(d_count.p, DType::I32, {1});
    Tensor row_tensor(d_row.p, DType::I32, {1});
    auto cache = paged_view(cache_k, cache_v, d_table);

    cudaStream_t stream        = nullptr;
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create paged kv append stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
               "begin paged kv append capture");
    ops::kv_cache_append_prefix(k, v, position_tensor, count_tensor, row_tensor, {0, tokens}, cache,
                                stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end paged kv append capture");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "instantiate paged kv append graph");

    const std::array<int, 3> counts{0, 7, tokens};
    const std::array<std::array<std::int32_t, kLogicalPages>, 3> mappings{
        std::array<std::int32_t, kLogicalPages>{0, 1, 2},
        std::array<std::int32_t, kLogicalPages>{2, 3, 4},
        std::array<std::int32_t, kLogicalPages>{5, 1, 4},
    };
    int failures = 0;
    for (std::size_t replay = 0; replay < counts.size(); ++replay) {
        const int commit_count = counts[replay];
        const std::vector<std::int32_t> mapping(mappings[replay].begin(), mappings[replay].end());
        cache_k.copy_from_host(initial_k.data(), cache_k.bytes());
        cache_v.copy_from_host(initial_v.data(), cache_v.bytes());
        d_count.copy_from_host(&commit_count, sizeof(commit_count));
        d_table.copy_from_host(mapping.data(), mapping.size() * sizeof(std::int32_t));
        cuda_check(cudaGraphLaunch(executable, stream), "launch paged kv append graph");
        cuda_synchronize(stream);

        auto expected_k = initial_k;
        auto expected_v = initial_v;
        append_oracle(expected_k, expected_v, host_k, host_v, positions, commit_count, false,
                      mapping);
        const std::string label =
            "kv_cache_append_prefix paged graph C=" + std::to_string(commit_count);
        failures +=
            verify_exact((label + " cache k").c_str(),
                         from_device<std::uint16_t>(cache_k.data(), cache_count), expected_k);
        failures +=
            verify_exact((label + " cache v").c_str(),
                         from_device<std::uint16_t>(cache_v.data(), cache_count), expected_v);
        failures += verify_exact((label + " block table unchanged").c_str(),
                                 from_device<std::int32_t>(d_table, mapping.size()), mapping);
    }

    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    failures += cache_k.verify_guards("paged kv append graph cache k guards");
    failures += cache_v.verify_guards("paged kv append graph cache v guards");
    return failures;
}

int batch_selector_case(bool cyclic, int cyclic_capacity = kDFlashWindow) {
    constexpr int tokens = 3;
    constexpr int batch  = 2;
    const std::vector<std::int32_t> counts{1, 3};
    const std::vector<std::int32_t> selectors{1, 0};
    const std::vector<std::int32_t> positions =
        cyclic ? std::vector<std::int32_t>{cyclic_capacity - 1,
                                           cyclic_capacity,
                                           cyclic_capacity + 1,
                                           5,
                                           6,
                                           7}
               : std::vector<std::int32_t>{63, 64, 65, 5, 6, 7};
    const std::size_t row_input_count  = static_cast<std::size_t>(kHeadDim) * kKVHeads * tokens;
    const std::size_t lane_cache_count = static_cast<std::size_t>(kHeadDim) * kKVHeads *
                                         (cyclic ? cyclic_capacity : kPage * kPhysicalPages);
    const auto host_k    = patterned_bits(row_input_count * batch, 0x31415926u);
    const auto host_v    = finite_patterned_bf16_bits(row_input_count * batch, 0x27182818u);
    const auto initial_k = patterned_bits(lane_cache_count * (cyclic ? batch : 1), 0x16180339u);
    const auto initial_v = patterned_bits(lane_cache_count * (cyclic ? batch : 1), 0x57721566u);
    const std::vector<std::int32_t> tables{0, 1, 2, 3, 4, 5};
    auto expected_k = initial_k;
    auto expected_v = initial_v;

    for (int b = 0; b < batch; ++b) {
        const std::vector<std::int32_t> mapping(
            tables.begin() +
                static_cast<std::ptrdiff_t>(selectors[static_cast<std::size_t>(b)] * kLogicalPages),
            tables.begin() + static_cast<std::ptrdiff_t>(
                                 (selectors[static_cast<std::size_t>(b)] + 1) * kLogicalPages));
        for (int token = 0; token < counts[static_cast<std::size_t>(b)]; ++token) {
            const int position = positions[static_cast<std::size_t>(b * tokens + token)];
            for (int head = 0; head < kKVHeads; ++head) {
                for (int d = 0; d < kHeadDim; ++d) {
                    const std::size_t src =
                        static_cast<std::size_t>(b) * row_input_count + input_index(d, head, token);
                    const std::size_t dst =
                        cyclic ? static_cast<std::size_t>(selectors[static_cast<std::size_t>(b)]) *
                                         lane_cache_count +
                                     cyclic_cache_index(d, head, position % cyclic_capacity,
                                                        cyclic_capacity)
                               : paged_cache_index(d, head, position, mapping);
                    expected_k[dst] = host_k[src];
                    expected_v[dst] = bf16_bits_to_f16_bits(host_v[src]);
                }
            }
        }
    }

    DeviceBuffer d_k         = to_device(host_k);
    DeviceBuffer d_v         = to_device(host_v);
    DeviceBuffer d_positions = to_device(positions);
    DeviceBuffer d_counts    = to_device(counts);
    DeviceBuffer d_selectors = to_device(selectors);
    DeviceBuffer d_tables    = cyclic ? DeviceBuffer(1) : to_device(tables);
    GuardedDeviceBuffer cache_k(initial_k.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer cache_v(initial_v.size() * sizeof(std::uint16_t));
    cache_k.copy_from_host(initial_k.data(), cache_k.bytes());
    cache_v.copy_from_host(initial_v.data(), cache_v.bytes());

    Tensor k(d_k.p, DType::BF16, {kHeadDim, kKVHeads, tokens, batch});
    Tensor v(d_v.p, DType::BF16, {kHeadDim, kKVHeads, tokens, batch});
    Tensor position_tensor(d_positions.p, DType::I32, {tokens, batch});
    Tensor count_tensor(d_counts.p, DType::I32, {batch});
    Tensor selector_tensor(d_selectors.p, DType::I32, {batch});
    constexpr ops::KVCacheAppendPrefixExecutionEnvelope envelope{0, tokens};
    if (cyclic) {
        ops::kv_cache_append_prefix(k, v, position_tensor, count_tensor, selector_tensor, envelope,
                                    cyclic_view(cache_k, cache_v, cyclic_capacity, batch), nullptr);
    } else {
        ops::kv_cache_append_prefix(k, v, position_tensor, count_tensor, selector_tensor, envelope,
                                    paged_view(cache_k, cache_v, d_tables, batch), nullptr);
    }
    cuda_synchronize();

    const std::string label =
        std::string("kv_cache_append_prefix B=2 ") +
        (cyclic ? "cyclic lanes capacity=" + std::to_string(cyclic_capacity) : "paged rows");
    int failures =
        verify_exact((label + " k").c_str(),
                     from_device<std::uint16_t>(cache_k.data(), expected_k.size()), expected_k);
    failures +=
        verify_exact((label + " v").c_str(),
                     from_device<std::uint16_t>(cache_v.data(), expected_v.size()), expected_v);
    failures += cache_k.verify_guards((label + " k guards").c_str());
    failures += cache_v.verify_guards((label + " v guards").c_str());
    return failures;
}

int cyclic_decode_batch_case(int capacity) {
    constexpr int tokens = 8;
    constexpr int batch  = 8;
    const std::array<std::int32_t, batch> counts{0, 1, 2, 3, 4, 5, 7, 8};
    const std::array<std::int32_t, batch> lanes{7, 0, 6, 1, 5, 2, 4, 3};
    std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens) * batch);
    for (int b = 0; b < batch; ++b) {
        const int first = 2 * capacity - 3 + 11 * b;
        for (int token = 0; token < tokens; ++token) {
            positions[static_cast<std::size_t>(b * tokens + token)] = first + token;
        }
    }

    const std::size_t row_input_count  = static_cast<std::size_t>(kHeadDim) * kKVHeads * tokens;
    const std::size_t lane_cache_count = static_cast<std::size_t>(kHeadDim) * kKVHeads * capacity;
    const auto host_k                  = patterned_bits(row_input_count * batch, 0x2468ace0u);
    const auto host_v    = finite_patterned_bf16_bits(row_input_count * batch, 0x13579bdfu);
    const auto initial_k = patterned_bits(lane_cache_count * batch, 0x10293847u);
    const auto initial_v = patterned_bits(lane_cache_count * batch, 0x56473829u);
    auto expected_k      = initial_k;
    auto expected_v      = initial_v;
    for (int b = 0; b < batch; ++b) {
        for (int token = 0; token < counts[static_cast<std::size_t>(b)]; ++token) {
            const int position = positions[static_cast<std::size_t>(b * tokens + token)];
            for (int head = 0; head < kKVHeads; ++head) {
                for (int d = 0; d < kHeadDim; ++d) {
                    const std::size_t src =
                        static_cast<std::size_t>(b) * row_input_count + input_index(d, head, token);
                    const std::size_t dst =
                        static_cast<std::size_t>(lanes[static_cast<std::size_t>(b)]) *
                            lane_cache_count +
                        cyclic_cache_index(d, head, position % capacity, capacity);
                    expected_k[dst] = host_k[src];
                    expected_v[dst] = bf16_bits_to_f16_bits(host_v[src]);
                }
            }
        }
    }

    const std::vector<std::int32_t> host_counts(counts.begin(), counts.end());
    const std::vector<std::int32_t> host_lanes(lanes.begin(), lanes.end());
    DeviceBuffer d_k         = to_device(host_k);
    DeviceBuffer d_v         = to_device(host_v);
    DeviceBuffer d_positions = to_device(positions);
    DeviceBuffer d_counts    = to_device(host_counts);
    DeviceBuffer d_lanes     = to_device(host_lanes);
    GuardedDeviceBuffer cache_k(initial_k.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer cache_v(initial_v.size() * sizeof(std::uint16_t));
    cache_k.copy_from_host(initial_k.data(), cache_k.bytes());
    cache_v.copy_from_host(initial_v.data(), cache_v.bytes());

    Tensor k(d_k.p, DType::BF16, {kHeadDim, kKVHeads, tokens, batch});
    Tensor v(d_v.p, DType::BF16, {kHeadDim, kKVHeads, tokens, batch});
    Tensor position_tensor(d_positions.p, DType::I32, {tokens, batch});
    Tensor count_tensor(d_counts.p, DType::I32, {batch});
    Tensor lane_tensor(d_lanes.p, DType::I32, {batch});
    ops::kv_cache_append_prefix(k, v, position_tensor, count_tensor, lane_tensor, {0, tokens},
                                cyclic_view(cache_k, cache_v, capacity, batch), nullptr);
    cuda_synchronize();

    const std::string label =
        "kv_cache_append_prefix cyclic decode B=8 capacity=" + std::to_string(capacity);
    int failures =
        verify_exact((label + " k").c_str(),
                     from_device<std::uint16_t>(cache_k.data(), expected_k.size()), expected_k);
    failures +=
        verify_exact((label + " v").c_str(),
                     from_device<std::uint16_t>(cache_v.data(), expected_v.size()), expected_v);
    failures += cache_k.verify_guards((label + " k guards").c_str());
    failures += cache_v.verify_guards((label + " v guards").c_str());
    return failures;
}

// Cyclic prefix qualification: the independent exact oracle above owns the codec. The
// destination remains live across calls, so every comparison also checks untouched slots,
// padding and unselected lanes.
class CyclicPrefixFixture {
    static constexpr int Lanes = 8;
    static constexpr std::array<int, Lanes> LaneOrder{7, 0, 4, 2, 6, 1, 5, 3};
    int capacity_, padded_;
    std::vector<std::uint16_t> expected_k_, expected_v_;
    GuardedDeviceBuffer cache_k_, cache_v_;
    std::array<int, Lanes> frontier_{};

public:
    explicit CyclicPrefixFixture(int capacity)
        : capacity_(capacity), padded_(capacity + 8),
          expected_k_(
              patterned_bits(static_cast<std::size_t>(kHeadDim) * padded_ * kKVHeads * Lanes, 91)),
          expected_v_(patterned_bits(expected_k_.size(), 137)), cache_k_(expected_k_.size() * 2),
          cache_v_(expected_v_.size() * 2) {
        cache_k_.copy_from_host(expected_k_.data(), expected_k_.size() * 2);
        cache_v_.copy_from_host(expected_v_.data(), expected_v_.size() * 2);
        for (int lane = 0; lane < Lanes; ++lane) frontier_[lane] = (lane + 2) * capacity - 3;
    }

    // kind=0 empty, kind=1 mixed zero/one/short/full, kind=2 full.
    int run(int width, int batch, int kind, bool replay, int upper = -1) {
        if (upper < 0) upper = width;
        const auto elements = static_cast<std::size_t>(kHeadDim) * kKVHeads * width * batch;
        std::vector<std::uint16_t> input_k(elements), input_v(elements);
        std::vector<int> positions(width * batch), counts(batch), lanes(batch);
        GuardedDeviceBuffer dk(elements * 2), dv(elements * 2), dp(positions.size() * 4),
            dc(batch * 4), dl(batch * 4);
        Tensor k(dk.data(), DType::BF16, {kHeadDim, kKVHeads, width, batch}),
            v(dv.data(), DType::BF16, {kHeadDim, kKVHeads, width, batch}),
            p(dp.data(), DType::I32, {width, batch}), c(dc.data(), DType::I32, {batch}),
            l(dl.data(), DType::I32, {batch});
        CyclicKVCacheLayerView cache{
            .k        = Tensor(cache_k_.data(), DType::BF16, {kHeadDim, padded_, kKVHeads, Lanes}),
            .v        = Tensor(cache_v_.data(), DType::FP16, {kHeadDim, padded_, kKVHeads, Lanes}),
            .capacity = static_cast<std::uint32_t>(capacity_),
            .padded_capacity = static_cast<std::uint32_t>(padded_),
            .num_kv_heads    = kKVHeads,
            .head_dim        = kHeadDim,
            .lane_capacity   = Lanes};
        const ops::KVCacheAppendPrefixExecutionEnvelope envelope{0,
                                                                 static_cast<std::uint32_t>(upper)};
        DeviceContext device;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        const auto launch = [&] {
            ops::kv_cache_append_prefix(k, v, p, c, l, envelope, cache, device.stream);
        };
        int failures = 0;
        for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
            for (std::size_t i = 0; i < elements; ++i) {
                auto kb = static_cast<std::uint16_t>(i * 40503 + width * 17 + phase * 103);
                auto vb = static_cast<std::uint16_t>(i * 17351 + width * 31 + phase * 211);
                if ((kb & 0x7f80u) == 0x7f80u) kb ^= 0x0080u;
                if ((vb & 0x7f80u) == 0x7f80u) vb ^= 0x0080u;
                input_k[i] = kb;
                input_v[i] = vb;
            }
            for (int b = 0; b < batch; ++b) {
                lanes[b]       = LaneOrder[(b + 3 * phase) % Lanes];
                const int mode = (b + phase) % 4;
                counts[b]      = kind == 0   ? 0
                                 : kind == 2 ? upper
                                 : mode == 0 ? upper
                                 : mode == 1 ? std::max(0, upper - 1)
                                 : mode == 2 ? std::min(1, upper)
                                             : 0;
                for (int t = 0; t < width; ++t) {
                    const auto src =
                        (static_cast<std::size_t>(b) * width + t) * kKVHeads * kHeadDim;
                    positions[b * width + t] = t < counts[b] ? frontier_[lanes[b]] + t : -1234567;
                    if (t >= counts[b]) {
                        std::fill_n(input_k.begin() + src, kKVHeads * kHeadDim, 0x7fc1);
                        std::fill_n(input_v.begin() + src, kKVHeads * kHeadDim, 0x7fff);
                        continue;
                    }
                    const int slot = positions[b * width + t] % capacity_;
                    for (int h = 0; h < kKVHeads; ++h)
                        for (int d = 0; d < kHeadDim; ++d) {
                            const auto source = src + h * kHeadDim + d;
                            const auto dst =
                                (((static_cast<std::size_t>(lanes[b]) * kKVHeads + h) * padded_ +
                                  slot) *
                                 kHeadDim) +
                                d;
                            expected_k_[dst] = input_k[source];
                            expected_v_[dst] = bf16_bits_to_f16_bits(input_v[source]);
                        }
                }
                frontier_[lanes[b]] += counts[b];
            }
            dk.copy_from_host(input_k.data(), input_k.size() * 2);
            dv.copy_from_host(input_v.data(), input_v.size() * 2);
            dp.copy_from_host(positions.data(), positions.size() * 4);
            dc.copy_from_host(counts.data(), batch * 4);
            dl.copy_from_host(lanes.data(), batch * 4);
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
            const std::string label =
                "cyclic prefix capacity=" + std::to_string(capacity_) +
                " Wc=" + std::to_string(width) + " B=" + std::to_string(batch) +
                " upper=" + std::to_string(upper) + " kind=" + std::to_string(kind) +
                (replay ? " graph " : " eager ") + std::to_string(phase);
            failures += verify_exact(
                (label + " cache K").c_str(),
                from_device<std::uint16_t>(cache_k_.data(), expected_k_.size()), expected_k_);
            failures += verify_exact(
                (label + " cache V").c_str(),
                from_device<std::uint16_t>(cache_v_.data(), expected_v_.size()), expected_v_);
            failures += verify_exact((label + " input K unchanged").c_str(),
                                     from_device<std::uint16_t>(dk.data(), elements), input_k);
            failures += verify_exact((label + " input V unchanged").c_str(),
                                     from_device<std::uint16_t>(dv.data(), elements), input_v);
            failures += verify_exact((label + " positions unchanged").c_str(),
                                     from_device<int>(dp.data(), positions.size()), positions);
            failures += verify_exact((label + " counts unchanged").c_str(),
                                     from_device<int>(dc.data(), batch), counts);
            failures += verify_exact((label + " lanes unchanged").c_str(),
                                     from_device<int>(dl.data(), batch), lanes);
            failures += cache_k_.verify_guards(label) + cache_v_.verify_guards(label) +
                        dk.verify_guards(label) + dv.verify_guards(label) +
                        dp.verify_guards(label) + dc.verify_guards(label) + dl.verify_guards(label);
        }
        return failures;
    }
};

int cyclic_variable_prefix_tests() {
    int failures = 0;
    CyclicPrefixFixture dflash2(2048);
    for (int batch = 1; batch <= 8; ++batch)
        for (int width = 1; width <= 16; ++width)
            failures += dflash2.run(width, batch, 1, batch == 1 || batch == 8);
    for (int width : {1, 3, 8, 9, 16})
        for (int batch : {1, 8}) {
            failures += dflash2.run(width, batch, 0, true);
            failures += dflash2.run(width, batch, 0, true, 0);
            failures += dflash2.run(width, batch, 2, true);
        }
    // Context extent is independent of K; only the copied prefix must fit the ring.
    failures += dflash2.run(16, 8, 1, true, 7);
    failures += dflash2.run(17, 1, 2, true);
    failures += dflash2.run(65, 1, 1, true);
    for (int width : {127, 128, 129}) failures += dflash2.run(width, 1, 2, true);
    failures += dflash2.run(17, 8, 1, true);
    failures += dflash2.run(4097, 1, 1, true, 16);
    failures += dflash2.run(2048, 1, 2, true);
    CyclicPrefixFixture dflash(4096);
    for (int width : {1, 3, 8, 9, 16, 17})
        for (int batch : {1, 8}) failures += dflash.run(width, batch, 1, true);
    failures += dflash.run(4096, 1, 2, true);
    return failures;
}


} // namespace

// KV-codec scales come from the token alone: no calibration, no dependence on what the
// cache held or on how the tokens were batched. The same 40 tokens (two pages, two heads) are
// appended three ways - one call into a zeroed cache; calls of 1, 7 and 32 tokens into a cache
// filled with 0xFF (NaN codes and scales); after a warm-up append of other tokens at the same
// positions, one token at a time in reverse order - and every written code and scale byte must be
// identical. Control: one flipped byte in a written row must be seen.
int order_independence_case(KvCacheStorage storage, const char* name) {
    constexpr int kHeads = 2, kTokens = 40, kFirst = 40, kLogical = 2, kPhysical = 5;
    const TestCacheLayout layout = test_cache_layout(storage);
    const std::vector<std::int32_t> mapping{1, 3};
    const std::size_t input_count = static_cast<std::size_t>(kFullHeadDim) * kHeads * kTokens;
    const auto make_input         = [&](std::uint32_t seed, float range) {
        std::vector<float> values(input_count);
        fill_uniform(values, seed, -range, range);
        std::vector<std::uint16_t> bits(input_count);
        for (std::size_t i = 0; i < input_count; ++i) { bits[i] = f32_to_bf16(values[i]); }
        return bits;
    };
    const auto real_k = make_input(0x5151u, 0.8F), real_v = make_input(0x6262u, 1.3F);
    const auto warm_k = make_input(0x7373u, 30.0F), warm_v = make_input(0x8484u, 0.01F);
    std::vector<std::int32_t> positions(kTokens);
    for (int t = 0; t < kTokens; ++t) { positions[static_cast<std::size_t>(t)] = kFirst + t; }
    DeviceBuffer d_real_k = to_device(real_k), d_real_v = to_device(real_v);
    DeviceBuffer d_warm_k = to_device(warm_k), d_warm_v = to_device(warm_v);
    DeviceBuffer d_positions = to_device(positions), d_mapping = to_device(mapping);
    // Planes in order: K codes, V codes, K scales, V scales.
    using PlaneSpec = std::pair<const TestVectorLayout*, bool>;
    const std::array<PlaneSpec, 4> specs{
        {{&layout.key, false}, {&layout.value, false}, {&layout.key, true}, {&layout.value, true}}};
    const auto plane_bytes = [&](const TestVectorLayout& vector, bool scale) {
        const int extent = scale ? vector.scale_extent : vector.code_extent;
        return std::max<std::size_t>(
            1, static_cast<std::size_t>(extent) * kPage * kHeads * kPhysical *
                   dtype_size(scale ? vector.scale_dtype : vector.code_dtype));
    };

    struct Cache {
        std::vector<DeviceBuffer> planes; // k codes, v codes, k scales, v scales
    };

    const auto make_cache = [&](int fill) {
        Cache cache;
        for (const auto& [vector, scale] : specs) {
            cache.planes.emplace_back(plane_bytes(*vector, scale));
            cache.planes.back().fill(fill);
        }
        return cache;
    };
    const auto view = [&](Cache& cache) {
        PagedKVLayerView out{
            .k_pages      = Tensor(cache.planes[0].p, layout.key.code_dtype,
                                   {layout.key.code_extent, kPage, kHeads, kPhysical}),
            .v_pages      = Tensor(cache.planes[1].p, layout.value.code_dtype,
                                   {layout.value.code_extent, kPage, kHeads, kPhysical}),
            .block_table  = Tensor(d_mapping.p, DType::I32, {kLogical}),
            .head_dim     = kFullHeadDim,
            .num_kv_heads = kHeads,
            .storage      = storage,
        };
        out.k_scale_pages = Tensor(cache.planes[2].p, layout.key.scale_dtype,
                                   {layout.key.scale_extent, kPage, kHeads, kPhysical});
        out.v_scale_pages = Tensor(cache.planes[3].p, layout.value.scale_dtype,
                                   {layout.value.scale_extent, kPage, kHeads, kPhysical});
        return out;
    };
    const auto append = [&](Cache& cache, const DeviceBuffer& k, const DeviceBuffer& v, int first,
                            int count) {
        const std::size_t offset = static_cast<std::size_t>(first) * kFullHeadDim * kHeads;
        Tensor kt(static_cast<std::uint16_t*>(k.p) + offset, DType::BF16,
                  {kFullHeadDim, kHeads, count});
        Tensor vt(static_cast<std::uint16_t*>(v.p) + offset, DType::BF16,
                  {kFullHeadDim, kHeads, count});
        Tensor pt(static_cast<std::int32_t*>(d_positions.p) + first, DType::I32, {count});
        ops::kv_cache_append(kt, vt, pt, view(cache), nullptr);
    };
    Cache whole = make_cache(0), chunked = make_cache(0xff), reversed = make_cache(0x5a);
    append(whole, d_real_k, d_real_v, 0, kTokens);
    append(chunked, d_real_k, d_real_v, 0, 1);
    append(chunked, d_real_k, d_real_v, 1, 7);
    append(chunked, d_real_k, d_real_v, 8, 32);
    append(reversed, d_warm_k, d_warm_v, 0, kTokens);
    for (int t = kTokens - 1; t >= 0; --t) { append(reversed, d_real_k, d_real_v, t, 1); }
    cuda_synchronize();

    // Bytes of every written row, plane by plane, in one vector.
    const auto written = [&](const Cache& cache) {
        std::vector<std::uint8_t> out;
        int plane = 0;
        for (const auto& [vector, scale] : specs) {
            const int extent       = scale ? vector->scale_extent : vector->code_extent;
            const std::size_t word = dtype_size(scale ? vector->scale_dtype : vector->code_dtype);
            const auto bytes       = from_device<std::uint8_t>(
                cache.planes[static_cast<std::size_t>(plane++)], plane_bytes(*vector, scale));
            if (extent == 0) { continue; }
            for (const int position : positions) {
                const int page = mapping[static_cast<std::size_t>(position / kPage)];
                for (int head = 0; head < kHeads; ++head) {
                    const std::size_t at =
                        full_cache_index(extent, 0, head, position, page, kHeads) * word;
                    out.insert(out.end(), bytes.begin() + static_cast<std::ptrdiff_t>(at),
                               bytes.begin() + static_cast<std::ptrdiff_t>(at + extent * word));
                }
            }
        }
        return out;
    };
    const auto reference    = written(whole);
    const auto count_differ = [&](const std::vector<std::uint8_t>& other) {
        std::size_t differ = 0;
        for (std::size_t i = 0; i < reference.size(); ++i) { differ += reference[i] != other[i]; }
        return differ;
    };
    const std::size_t chunked_differ  = count_differ(written(chunked));
    const std::size_t reversed_differ = count_differ(written(reversed));
    // Control: flip one byte of the chunked cache's first written K code row.
    {
        const std::size_t at =
            full_cache_index(layout.key.code_extent, 0, 0, kFirst, mapping[0], kHeads) *
            dtype_size(layout.key.code_dtype);
        std::uint8_t byte = 0;
        cuda_check(cudaMemcpy(&byte, static_cast<std::uint8_t*>(chunked.planes[0].p) + at, 1,
                              cudaMemcpyDeviceToHost),
                   "read control byte");
        byte ^= 0x01;
        cuda_check(cudaMemcpy(static_cast<std::uint8_t*>(chunked.planes[0].p) + at, &byte, 1,
                              cudaMemcpyHostToDevice),
                   "write control byte");
    }
    const std::size_t control_differ = count_differ(written(chunked));
    std::printf(
        "KV ORDER %s: %zu written bytes; chunked 1+7+32 on a NaN cache: %zu differ, reversed "
        "after a warm-up: %zu differ (must be 0); CONTROL one flipped byte: %zu differ "
        "(must be 1)\n",
        name, reference.size(), chunked_differ, reversed_differ, control_differ);
    return (chunked_differ != 0) + (reversed_differ != 0) + (control_differ != 1) +
           (reference.empty() ? 1 : 0);
}

// Paged prefix append at a registered head width (D=128, and D=64 for gpt-oss's DFlash drafter):
// Two independent rows cross page and block boundaries. The exact oracle copies K and
// converts V to FP16.
int paged_head_dim_case(int head_dim, int tokens = 11) {
    constexpr int batch  = 2;
    const std::vector<std::int32_t> counts{tokens, 4};
    const std::vector<std::int32_t> selectors{1, 0};
    std::vector<std::int32_t> positions;
    for (int t = 0; t < tokens; ++t) positions.push_back(58 + t);
    for (int t = 0; t < tokens; ++t) positions.push_back(125 + t);
    const auto input_index_d = [&](int d, int head, int token) {
        return static_cast<std::size_t>(d) +
               static_cast<std::size_t>(head_dim) *
                   (static_cast<std::size_t>(head) +
                    static_cast<std::size_t>(kKVHeads) * static_cast<std::size_t>(token));
    };
    const auto cache_index_d = [&](int d, int head, int position,
                                   const std::vector<std::int32_t>& mapping) {
        const int physical_page = mapping.at(static_cast<std::size_t>(position / kPage));
        return static_cast<std::size_t>(d) +
               static_cast<std::size_t>(head_dim) *
                   (static_cast<std::size_t>(position % kPage) +
                    static_cast<std::size_t>(kPage) *
                        (static_cast<std::size_t>(physical_page) +
                         static_cast<std::size_t>(kPhysicalPages) * static_cast<std::size_t>(head)));
    };
    const std::size_t row_input_count = static_cast<std::size_t>(head_dim) * kKVHeads * tokens;
    const std::size_t cache_count =
        static_cast<std::size_t>(head_dim) * kKVHeads * kPage * kPhysicalPages;
    const auto host_k    = patterned_bits(row_input_count * batch, 0x0badf00du);
    const auto host_v    = finite_patterned_bf16_bits(row_input_count * batch, 0x0ddba11u);
    const auto initial_k = patterned_bits(cache_count, 0x5eed1234u);
    const auto initial_v = patterned_bits(cache_count, 0x5eed5678u);
    const std::vector<std::int32_t> tables{0, 1, 2, 5, 3, 4};
    auto expected_k = initial_k;
    auto expected_v = initial_v;
    for (int b = 0; b < batch; ++b) {
        const int row = selectors[static_cast<std::size_t>(b)];
        const std::vector<std::int32_t> mapping(
            tables.begin() + static_cast<std::ptrdiff_t>(row * kLogicalPages),
            tables.begin() + static_cast<std::ptrdiff_t>((row + 1) * kLogicalPages));
        for (int token = 0; token < counts[static_cast<std::size_t>(b)]; ++token) {
            const int position = positions[static_cast<std::size_t>(b * tokens + token)];
            for (int head = 0; head < kKVHeads; ++head) {
                for (int d = 0; d < head_dim; ++d) {
                    const std::size_t src =
                        static_cast<std::size_t>(b) * row_input_count + input_index_d(d, head, token);
                    const std::size_t dst = cache_index_d(d, head, position, mapping);
                    expected_k[dst]       = host_k[src];
                    expected_v[dst]       = bf16_bits_to_f16_bits(host_v[src]);
                }
            }
        }
    }

    DeviceBuffer d_k         = to_device(host_k);
    DeviceBuffer d_v         = to_device(host_v);
    DeviceBuffer d_positions = to_device(positions);
    DeviceBuffer d_counts    = to_device(counts);
    DeviceBuffer d_selectors = to_device(selectors);
    DeviceBuffer d_tables    = to_device(tables);
    GuardedDeviceBuffer cache_k(cache_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer cache_v(cache_count * sizeof(std::uint16_t));
    cache_k.copy_from_host(initial_k.data(), cache_k.bytes());
    cache_v.copy_from_host(initial_v.data(), cache_v.bytes());

    Tensor k(d_k.p, DType::BF16, {head_dim, kKVHeads, tokens, batch});
    Tensor v(d_v.p, DType::BF16, {head_dim, kKVHeads, tokens, batch});
    Tensor position_tensor(d_positions.p, DType::I32, {tokens, batch});
    Tensor count_tensor(d_counts.p, DType::I32, {batch});
    Tensor selector_tensor(d_selectors.p, DType::I32, {batch});
    const PagedKVBatchLayerView cache{
        .k_pages      = Tensor(cache_k.data(), DType::BF16, {head_dim, kPage, kPhysicalPages, kKVHeads}),
        .v_pages      = Tensor(cache_v.data(), DType::FP16, {head_dim, kPage, kPhysicalPages, kKVHeads}),
        .block_tables = Tensor(d_tables.p, DType::I32, {kLogicalPages, batch}),
        .head_dim     = head_dim,
        .num_kv_heads = kKVHeads,
        .storage      = KvCacheStorage::BFloat16,
    };
    ops::kv_cache_append_prefix(k, v, position_tensor, count_tensor, selector_tensor,
                                {0, static_cast<std::uint32_t>(tokens)}, cache, nullptr);
    cuda_synchronize();

    const std::string label = "kv_cache_append_prefix paged D=" + std::to_string(head_dim) +
                              " B=2 T=" + std::to_string(tokens);
    int failures =
        verify_exact((label + " k").c_str(),
                     from_device<std::uint16_t>(cache_k.data(), expected_k.size()), expected_k);
    failures +=
        verify_exact((label + " v").c_str(),
                     from_device<std::uint16_t>(cache_v.data(), expected_v.size()), expected_v);
    failures += cache_k.verify_guards((label + " k guards").c_str());
    failures += cache_v.verify_guards((label + " v guards").c_str());
    return failures;
}

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "kv_cache_append: SKIP (CUDA unavailable)\n";
        return 77;
    }

    const bool nvfp4_only = argc == 2 && std::string_view(argv[1]) == "--nvfp4-only";
    const bool k8v4_only  = argc == 2 && std::string_view(argv[1]) == "--k8v4-only";
    if (argc != 1 && !nvfp4_only && !k8v4_only) {
        std::cerr << "usage: ninferno_kv_cache_append_test [--nvfp4-only|--k8v4-only]\n";
        return 2;
    }

    int failures = 0;
    if (nvfp4_only || k8v4_only) {
        const KvCacheStorage storage =
            nvfp4_only ? KvCacheStorage::Nvfp4Group16 : KvCacheStorage::Fp8KeyNvfp4Value;
        for (const int kv_heads : {4, 2}) { failures += full_append_case(kv_heads, storage); }
        failures += full_append_case(2, storage, 129);
        if (failures != 0) {
            std::cerr << (nvfp4_only ? "nvfp4" : "k8v4") << " kv_cache_append failures=" << failures
                      << '\n';
            return 1;
        }
        std::cout << (nvfp4_only ? "nvfp4" : "k8v4") << " kv_cache_append independent: PASS\n";
        return 0;
    }

    for (const int kv_heads : {4, 2}) {
        failures += full_append_case(kv_heads, KvCacheStorage::BFloat16);
        failures += full_append_case(kv_heads, KvCacheStorage::Int8Group64);
        failures += full_append_case(kv_heads, KvCacheStorage::Fp8E4M3Row256);
        failures += full_append_case(kv_heads, KvCacheStorage::Nvfp4Group16);
        failures += full_append_case(kv_heads, KvCacheStorage::Fp8KeyNvfp4Value);
    }
    failures += full_append_case(2, KvCacheStorage::Int8Group64, 127);
    failures += full_append_case(2, KvCacheStorage::Int8Group64, 128);
    // The INT8 writer gives short grids two warps a CTA: from eight rows (tokens times four heads)
    // to two rows an SM. A token before, at and past either end.
    const int last_short = device_class().sms / 2;
    for (const int tokens : {1, 2, last_short, last_short + 1}) {
        failures += full_append_case(4, KvCacheStorage::Int8Group64, tokens);
    }
    for (const int tokens : {1, 16, 33, 65}) {
        failures += full_append_case(4, KvCacheStorage::Nvfp4Group16, tokens);
        failures += full_append_case(4, KvCacheStorage::Fp8KeyNvfp4Value, tokens);
    }
    // All packet starts are aligned except for an explicit BF16 view.
    // The two-head route handles page tiles, the other uses row tiles.
    for (const int heads : {2, 4}) {
        const int threshold = 32 * device_class().sms / heads;
        for (int t : {threshold - 1, threshold, threshold + 1})
            failures += full_append_case(heads, KvCacheStorage::Fp8KeyNvfp4Value, t);
        failures += full_append_case(heads, KvCacheStorage::Fp8KeyNvfp4Value, threshold, true);
    }
    failures += full_append_case(2, KvCacheStorage::Int8Group64, 129);
    // Both INT8 kernels accept BF16 source slices off a 16-byte address.
    failures += full_append_case(4, KvCacheStorage::Int8Group64, 17, true);
    failures += full_append_case(2, KvCacheStorage::Int8Group64, 129, true);
    failures += full_append_case(2, KvCacheStorage::Fp8E4M3Row256, 127);
    failures += full_append_case(2, KvCacheStorage::Fp8E4M3Row256, 128);
    failures += full_append_case(2, KvCacheStorage::Fp8E4M3Row256, 129);
    // Single-request packets must keep all E4M3 and FP16 scale
    // bits, including the offset view which falls back to scalar loads.
    for (int heads : {2, 4}) {
        for (int t : {15, 16, 17, 257})
            failures += full_append_case(heads, KvCacheStorage::Fp8E4M3Row256, t);
        failures += full_append_case(heads, KvCacheStorage::Fp8E4M3Row256, 257, true);
    }
    // Two-warp FP8 blocks start at eight rows and end at one CTA per SM.
    for (const int tokens : {1, 2, last_short, last_short + 1}) {
        failures += full_append_case(4, KvCacheStorage::Fp8E4M3Row256, tokens);
    }
    failures += full_append_case(2, KvCacheStorage::Nvfp4Group16, 129);
    failures += full_append_case(2, KvCacheStorage::Nvfp4Group16, 129, true);
    failures += full_append_case(4, KvCacheStorage::Nvfp4Group16, 3, true);
    failures += full_append_case(4, KvCacheStorage::Fp8KeyNvfp4Value, 3, true);
    failures += full_append_case(2, KvCacheStorage::Fp8KeyNvfp4Value, 127);
    failures += full_append_case(2, KvCacheStorage::Fp8KeyNvfp4Value, 128);
    failures += full_append_case(2, KvCacheStorage::Fp8KeyNvfp4Value, 129);
    failures += run_case(1, 0, 0, false, {0, 1, 2});
    failures += run_case(1, 1, 63, false, {2, 3, 4});
    failures += run_case(16, 7, 60, false, {5, 1, 4}, 5);
    failures += run_case(16, 16, 120, false, {2, 5, 0});
    for (int d : {64, 128}) {
        failures += run_projected_layers(d);
        // Every pair width with both optional bias states.
        for (bool bias : {false, true}) {
            failures += run_projected_prefix(d, true, bias);
            failures += run_projected_prefix(d, false, bias);
        }
    }
    failures += run_projected_draft_ring(kDFlash2Window);
    failures += run_projected_draft_ring(kDFlashWindow);
    failures += run_projected_int8(false, false);
    failures += run_projected_int8(false, true);
    // Also cover the branch that has no phase exchange at the ring wrap.
    failures += run_projected_int8(true, false);
    failures += run_projected_int8(true, true);
    failures += run_case(1, 0, kDFlashWindow - 1, true);
    failures += run_case(1, 1, 2 * kDFlashWindow - 1, true);
    failures += run_case(16, 7, 2 * kDFlashWindow - 2, true);
    failures += run_case(16, 16, 3 * kDFlashWindow - 8, true, {}, 16);
    failures += run_case(1, 0, kDFlash2Window - 1, true, {}, 0, kDFlash2Window);
    failures += run_case(1, 1, 2 * kDFlash2Window - 1, true, {}, 0, kDFlash2Window);
    failures += run_case(8, 7, 2 * kDFlash2Window - 2, true, {}, 0, kDFlash2Window);
    failures += run_case(8, 8, 3 * kDFlash2Window - 4, true, {}, 8, kDFlash2Window);
    failures += run_case(kDFlash2Window, kDFlash2Window, 3 * kDFlash2Window - kDFlash2Window / 2,
                         true, {}, kDFlash2Window, kDFlash2Window);
    failures += cyclic_graph_replay_case(kDFlashWindow, 16);
    failures += cyclic_graph_replay_case(kDFlash2Window, 8);
    failures += paged_graph_replay_case();
    failures += batch_selector_case(true, kDFlashWindow);
    failures += batch_selector_case(false);
    failures += paged_head_dim_case(128);
    failures += paged_head_dim_case(64);
    for (const int width : {63, 64, 65}) {
        failures += paged_head_dim_case(64, width);
        failures += paged_head_dim_case(128, width);
    }
    failures += cyclic_decode_batch_case(kDFlashWindow);
    failures += cyclic_decode_batch_case(kDFlash2Window);
    failures += cyclic_variable_prefix_tests();
    failures += order_independence_case(KvCacheStorage::Int8Group64, "int8-g64");
    failures += order_independence_case(KvCacheStorage::Fp8KeyNvfp4Value, "k8v4");
    failures += order_independence_case(KvCacheStorage::Fp8E4M3Row256, "fp8-row256");
    failures += order_independence_case(KvCacheStorage::Nvfp4Group16, "nvfp4-g16");

    if (failures != 0) {
        std::cerr << "kv_cache_append failures=" << failures << '\n';
        return 1;
    }
    std::cout << "kv_cache_append: PASS\n";
    return 0;
}
