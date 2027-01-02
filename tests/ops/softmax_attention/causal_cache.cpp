#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "ninferno/ops/kv_cache_append.h"
#include "ninferno/ops/sigmoid_mul.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/softmax_attention.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"
#include "ops/softmax_attention/dense/causal_cache/int8/volta_splitd.h"
#include "ops/softmax_attention/oracle.h"
#include "ops/workspace_query.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include "core/decode_graph.h"
#include "core/device.h"
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr std::int32_t kHeadDim          = 256;
constexpr std::int32_t kQuantGroup       = 64;
constexpr std::int32_t kQuantGroups      = kHeadDim / kQuantGroup;
constexpr std::int32_t kFp8QuantGroup    = kHeadDim;
constexpr std::int32_t kFp8QuantGroups   = 1;
constexpr std::int32_t kNvfp4QuantGroup  = 16;
constexpr std::int32_t kNvfp4QuantGroups = kHeadDim / kNvfp4QuantGroup;
constexpr std::int32_t kNvfp4CodeBytes   = kHeadDim / 2;
constexpr float kAttentionScale          = 0.0625f;
constexpr std::uint16_t kOutputCanary    = 0x7fc1u;

// CPU workers for the host fixtures and the FP64 oracle: half the host's hardware threads (the
// stands run host-labelled tests four at a time beside this serial GPU queue), or
// NINFERNO_TEST_CPU_THREADS when it is set. Every parallel loop below hands each worker whole
// rows or elements that it alone writes and keeps every FP64 sum in its serial order, so neither
// the fixture bytes nor the oracle depend on the count.
int host_workers() {
    static const int workers = [] {
        if (const char* text = std::getenv("NINFERNO_TEST_CPU_THREADS"); text && *text) {
            const int requested = std::atoi(text);
            if (requested > 0) return requested;
        }
        return static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2));
    }();
    return workers;
}

// Set on parallel_ranges' workers: a loop inside a worker (make_cache's K and V planes) runs on
// that worker alone, so the process never runs more than host_workers() of them.
thread_local bool inside_worker = false;

// Runs f(first, last) over [0, count) in contiguous ranges of at least `grain` items on up to
// host_workers() threads, and rethrows a worker's exception.
template <typename F>
void parallel_ranges(std::int64_t count, std::int64_t grain, F f) {
    const int workers = inside_worker
                            ? 1
                            : static_cast<int>(std::clamp<std::int64_t>(
                                  count / std::max<std::int64_t>(grain, 1), 1, host_workers()));
    if (workers == 1) {
        if (count > 0) f(std::int64_t{0}, count);
        return;
    }
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(workers));
    {
        std::vector<std::jthread> threads;
        threads.reserve(static_cast<std::size_t>(workers));
        for (int w = 0; w < workers; ++w)
            threads.emplace_back([&, w] {
                inside_worker = true;
                try {
                    f(count * w / workers, count * (w + 1) / workers);
                } catch (...) { errors[static_cast<std::size_t>(w)] = std::current_exception(); }
            });
    }
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);
}

// A1 and A3 use one fixed criterion for each registered storage profile; token count, geometry,
// execution envelope, and private launch route do not select or relax it.
// Native INT8-G64 / FP8 Q quantization is an accepted production approximation. The unchanged
// FP64 oracle includes its error. Small, unit-RMS and RMS1.8 Q/K fixtures qualify that budget.
// These are conformance-domain budgets, not bounds for arbitrary BF16 inputs or KV quality scores.
constexpr ReductionCriterion kAttentionBf16Criterion{
    /*relative_l2*/ 2.8e-3,
    /*gross_absolute*/ 1.0e-3,
    /*gross_relative_to_max_reference*/ 2.7e-3,
};

// The prompt kernel sums a score's products in FP16, eight steps of 16 in each half of the head
// (DECISIONS 375). The scores of the RMS1.8 fixtures reach a few hundred there, where a step rounds
// by up to 1/16 to 1/8: a row's output then moves by 0.2 % on the mean and by 0.5 % at most (a
// simulation of 60 rows over 3000 keys).
constexpr ReductionCriterion kAttentionBf16PromptCriterion{
    /*relative_l2*/ 8.0e-3,
    /*gross_absolute*/ 1.0e-3,
    /*gross_relative_to_max_reference*/ 1.0e-2,
};

constexpr ReductionCriterion kAttentionInt8Criterion{
    /*relative_l2*/ 2.0e-2,
    /*gross_absolute*/ 1.1e-3,
    /*gross_relative_to_max_reference*/ 4.0e-2,
};

constexpr ReductionCriterion kAttentionFp8Criterion{
    /*relative_l2*/ 8.0e-2,
    /*gross_absolute*/ 4.0e-3,
    /*gross_relative_to_max_reference*/ 1.1e-1,
};

constexpr ReductionCriterion kAttentionNvfp4Criterion{
    /*relative_l2*/ 1.5e-2,
    /*gross_absolute*/ 5.0e-3,
    /*gross_relative_to_max_reference*/ 1.1e-2,
};

constexpr ReductionCriterion kAttentionK8V4Criterion{
    /*relative_l2*/ 8.0e-2,
    /*gross_absolute*/ 5.0e-3,
    /*gross_relative_to_max_reference*/ 1.1e-1,
};

struct TestVectorLayout {
    DType code_dtype;
    std::int32_t code_extent;
    DType scale_dtype;
    std::int32_t scale_extent;
};

struct TestCacheLayout {
    TestVectorLayout key;
    TestVectorLayout value;
};

TestCacheLayout test_cache_layout(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return {{DType::BF16, kHeadDim, DType::U8, 0}, {DType::FP16, kHeadDim, DType::U8, 0}};
    case KvCacheStorage::Int8Group64:
        return {{DType::I8, kHeadDim, DType::FP16, kQuantGroups},
                {DType::I8, kHeadDim, DType::FP16, kQuantGroups}};
    case KvCacheStorage::Fp8E4M3Row256:
        return {{DType::FP8_E4M3FN, kHeadDim, DType::FP16, kFp8QuantGroups},
                {DType::FP8_E4M3FN, kHeadDim, DType::FP16, kFp8QuantGroups}};
    case KvCacheStorage::Nvfp4Group16:
        return {{DType::U8, kNvfp4CodeBytes, DType::U8, kNvfp4QuantGroups},
                {DType::U8, kNvfp4CodeBytes, DType::U8, kNvfp4QuantGroups}};
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {{DType::FP8_E4M3FN, kHeadDim, DType::FP16, kFp8QuantGroups},
                {DType::U8, kNvfp4CodeBytes, DType::U8, kNvfp4QuantGroups}};
    }
    throw std::invalid_argument("unsupported test KV storage");
}

struct Geometry {
    const char* name;
    std::int32_t q_heads;
    std::int32_t kv_heads;

    [[nodiscard]] std::int32_t query_group() const { return q_heads / kv_heads; }
};

// Every geometry the op admits (require_causal_geometry): Qwen3.5/3.6 27B, 35B-A3B, and the
// small Qwen3.5 0.8B/2B (8/2) and 4B/9B (16/4). The indexed cases below pin the first two.
constexpr Geometry kGeometries[] = {
    {"d256-h24-kv4", 24, 4},
    {"d256-h16-kv2", 16, 2},
    {"d256-h8-kv2", 8, 2},
    {"d256-h16-kv4", 16, 4},
};

ops::AttentionHeadGeometry op_geometry(const Geometry& geometry) {
    return {kHeadDim, geometry.q_heads, geometry.kv_heads};
}

struct AttentionCase {
    std::int32_t tokens;
    std::int32_t base;
    std::uint32_t envelope_max;
    std::uint32_t seed;
    bool zero_q        = false;
    bool graph_replay  = false;
    float qk_amplitude = 0.25f;
};

enum class MappingPattern { Identity, Offset, Fragmented };

const char* mapping_name(MappingPattern pattern) {
    switch (pattern) {
    case MappingPattern::Identity:
        return "identity";
    case MappingPattern::Offset:
        return "offset";
    case MappingPattern::Fragmented:
        return "fragmented";
    }
    return "unknown";
}

std::int32_t align_up_page(std::int32_t value) {
    constexpr std::int32_t kFixtureAlignment = 2 * kPagedKVPageSize;
    return ((value + kFixtureAlignment - 1) / kFixtureAlignment) * kFixtureAlignment;
}

std::int32_t physical_page_count(std::int32_t logical_pages, MappingPattern pattern) {
    switch (pattern) {
    case MappingPattern::Identity:
        return logical_pages;
    case MappingPattern::Offset:
        return logical_pages + 2;
    case MappingPattern::Fragmented:
        return 2 * logical_pages + 1;
    }
    return 0;
}

std::vector<std::int32_t> make_block_table(std::int32_t populated_pages, std::int32_t table_pages,
                                           MappingPattern pattern) {
    std::vector<std::int32_t> table(static_cast<std::size_t>(table_pages), -1);
    switch (pattern) {
    case MappingPattern::Identity:
        for (std::int32_t page = 0; page < populated_pages; ++page) { table[page] = page; }
        break;
    case MappingPattern::Offset:
        for (std::int32_t page = 0; page < populated_pages; ++page) { table[page] = page + 1; }
        break;
    case MappingPattern::Fragmented:
        for (std::int32_t page = 0; page < populated_pages; ++page) { table[page] = 2 * page + 1; }
        break;
    }
    return table;
}

std::size_t q_index(const Geometry& geometry, std::int32_t head, std::int32_t d,
                    std::int32_t token) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(head) +
                static_cast<std::size_t>(geometry.q_heads) * static_cast<std::size_t>(token));
}

std::size_t kv_input_index(const Geometry& geometry, std::int32_t head, std::int32_t d,
                           std::int32_t token) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(head) +
                static_cast<std::size_t>(geometry.kv_heads) * static_cast<std::size_t>(token));
}

std::size_t cache_index(const Geometry& geometry, std::int32_t padded_context, std::int32_t head,
                        std::int32_t position, std::int32_t d) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(position) +
                static_cast<std::size_t>(padded_context) * static_cast<std::size_t>(head));
}

std::size_t logical_plane_index(std::int32_t leading_extent, const Geometry& geometry,
                                std::int32_t padded_context, std::int32_t head,
                                std::int32_t position, std::int32_t leading) {
    return static_cast<std::size_t>(leading) +
           static_cast<std::size_t>(leading_extent) *
               (static_cast<std::size_t>(position) +
                static_cast<std::size_t>(padded_context) * static_cast<std::size_t>(head));
}

std::size_t scale_index(const Geometry& geometry, std::int32_t padded_context, std::int32_t head,
                        std::int32_t position, std::int32_t group) {
    (void)geometry;
    return static_cast<std::size_t>(group) +
           static_cast<std::size_t>(kQuantGroups) *
               (static_cast<std::size_t>(position) +
                static_cast<std::size_t>(padded_context) * static_cast<std::size_t>(head));
}

std::size_t cache_elements(const Geometry& geometry, std::int32_t padded_context) {
    return static_cast<std::size_t>(kHeadDim) * static_cast<std::size_t>(padded_context) *
           static_cast<std::size_t>(geometry.kv_heads);
}

std::size_t scale_elements(const Geometry& geometry, std::int32_t padded_context) {
    return static_cast<std::size_t>(kQuantGroups) * static_cast<std::size_t>(padded_context) *
           static_cast<std::size_t>(geometry.kv_heads);
}

std::size_t fp8_scale_index(const Geometry& geometry, std::int32_t padded_context,
                            std::int32_t head, std::int32_t position) {
    (void)geometry;
    return static_cast<std::size_t>(position) +
           static_cast<std::size_t>(padded_context) * static_cast<std::size_t>(head);
}

std::size_t fp8_scale_elements(const Geometry& geometry, std::int32_t padded_context) {
    return static_cast<std::size_t>(padded_context) * static_cast<std::size_t>(geometry.kv_heads);
}

std::size_t paged_index(std::int32_t leading_extent, const Geometry& geometry,
                        std::int32_t physical_page, std::int32_t head, std::int32_t position,
                        std::int32_t leading) {
    return static_cast<std::size_t>(leading) +
           static_cast<std::size_t>(leading_extent) *
               (static_cast<std::size_t>(position % kPagedKVPageSize) +
                static_cast<std::size_t>(kPagedKVPageSize) *
                    (static_cast<std::size_t>(head) + static_cast<std::size_t>(geometry.kv_heads) *
                                                          static_cast<std::size_t>(physical_page)));
}

std::size_t physical_plane_elements(std::int32_t leading_extent, const Geometry& geometry,
                                    std::int32_t physical_pages) {
    return static_cast<std::size_t>(leading_extent) * kPagedKVPageSize * geometry.kv_heads *
           physical_pages;
}

// Runs f(head, position) over every (head, position) row of a cache on host_workers() threads.
// Callers write only the row's own elements (the block tables map logical pages one to one).
template <typename F>
void for_each_cache_row(std::int32_t heads, std::int32_t positions, F f) {
    const std::int64_t rows = static_cast<std::int64_t>(heads) * positions;
    parallel_ranges(rows, 256, [&](std::int64_t first, std::int64_t last) {
        for (std::int64_t r = first; r < last; ++r)
            f(static_cast<std::int32_t>(r / positions), static_cast<std::int32_t>(r % positions));
    });
}

template <typename T>
void scatter_paged_into(const std::vector<T>& logical, std::int32_t leading_extent,
                        const Geometry& geometry, std::int32_t logical_capacity,
                        std::span<const std::int32_t> block_table, std::vector<T>& physical) {
    for_each_cache_row(
        geometry.kv_heads, logical_capacity, [&](std::int32_t head, std::int32_t position) {
            const std::int32_t page =
                block_table[static_cast<std::size_t>(position) / kPagedKVPageSize];
            for (std::int32_t leading = 0; leading < leading_extent; ++leading) {
                const std::size_t source = static_cast<std::size_t>(leading) +
                                           static_cast<std::size_t>(leading_extent) *
                                               (static_cast<std::size_t>(position) +
                                                static_cast<std::size_t>(logical_capacity) * head);
                physical[paged_index(leading_extent, geometry, page, head, position, leading)] =
                    logical[source];
            }
        });
}

template <typename T>
std::vector<T> scatter_paged(const std::vector<T>& logical, std::int32_t leading_extent,
                             const Geometry& geometry, std::int32_t logical_capacity,
                             std::span<const std::int32_t> block_table,
                             std::int32_t physical_pages) {
    std::vector<T> physical(static_cast<std::size_t>(leading_extent) * kPagedKVPageSize *
                            static_cast<std::size_t>(geometry.kv_heads) *
                            static_cast<std::size_t>(physical_pages));
    scatter_paged_into(logical, leading_extent, geometry, logical_capacity, block_table, physical);
    return physical;
}

template <typename T>
std::vector<T> gather_paged(std::span<const T> physical, std::int32_t leading_extent,
                            const Geometry& geometry, std::int32_t logical_capacity,
                            std::span<const std::int32_t> block_table) {
    std::vector<T> logical(static_cast<std::size_t>(leading_extent) * logical_capacity *
                           static_cast<std::size_t>(geometry.kv_heads));
    for_each_cache_row(
        geometry.kv_heads, logical_capacity, [&](std::int32_t head, std::int32_t position) {
            const std::int32_t page =
                block_table[static_cast<std::size_t>(position) / kPagedKVPageSize];
            for (std::int32_t leading = 0; leading < leading_extent; ++leading) {
                const std::size_t target = static_cast<std::size_t>(leading) +
                                           static_cast<std::size_t>(leading_extent) *
                                               (static_cast<std::size_t>(position) +
                                                static_cast<std::size_t>(logical_capacity) * head);
                logical[target] =
                    physical[paged_index(leading_extent, geometry, page, head, position, leading)];
            }
        });
    return logical;
}

// Element-wise conversions split over workers; each element is converted on its own.
constexpr std::int64_t kElementsPerWorker = 1 << 16;

std::vector<float> make_bf16_values(std::size_t count, std::uint32_t seed, float lo, float hi) {
    std::vector<float> values(count);
    fill_uniform(values, seed, lo, hi);
    // round_to_bf16, element by element.
    parallel_ranges(std::int64_t(count), kElementsPerWorker,
                    [&](std::int64_t first, std::int64_t last) {
                        for (auto i = first; i < last; ++i)
                            values[i] = bf16_to_f32(f32_to_bf16(values[i]));
                    });
    return values;
}

std::vector<std::uint16_t> to_bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    parallel_ranges(std::int64_t(values.size()), kElementsPerWorker,
                    [&](std::int64_t first, std::int64_t last) {
                        for (auto i = first; i < last; ++i) bits[i] = f32_to_bf16(values[i]);
                    });
    return bits;
}

std::vector<double> bf16_bits_to_double(const std::vector<std::uint16_t>& bits) {
    std::vector<double> values(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        values[i] = static_cast<double>(bf16_to_f32(bits[i]));
    }
    return values;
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
    if (half_exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
    if (half_exp <= 0) {
        if (half_exp < -10) { return static_cast<std::uint16_t>(sign); }
        mantissa |= 0x00800000u;
        const int shift             = 14 - half_exp;
        std::uint32_t half_mantissa = mantissa >> shift;
        const std::uint32_t halfway = 1u << (shift - 1);
        const std::uint32_t tail    = mantissa & ((1u << shift) - 1u);
        if (tail > halfway || (tail == halfway && (half_mantissa & 1u) != 0u)) { ++half_mantissa; }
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
            if (rounded_exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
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

float round_to_f16(float value) { return f16_bits_to_f32(f32_to_f16_bits(value)); }

std::vector<std::uint16_t> to_f16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    parallel_ranges(std::int64_t(values.size()), kElementsPerWorker,
                    [&](std::int64_t first, std::int64_t last) {
                        for (auto i = first; i < last; ++i) bits[i] = f32_to_f16_bits(values[i]);
                    });
    return bits;
}

std::int32_t round_even_to_i32(float value) {
    const float lower_f  = std::floor(value);
    const float fraction = value - lower_f;
    std::int32_t lower   = static_cast<std::int32_t>(lower_f);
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

float decode_e4m3fn(std::uint8_t code) {
    const float magnitude = decode_e4m3fn_positive(code & 0x7fU);
    return (code & 0x80U) == 0 ? magnitude : -magnitude;
}

std::uint8_t encode_e4m3fn_rne_satfinite(float value) {
    static const auto codebook = [] {
        std::array<float, 127> values{};
        for (int code = 0; code < 127; ++code) values[code] = decode_e4m3fn_positive(code);
        return values;
    }();
    const bool negative   = std::signbit(value);
    const float magnitude = std::abs(value);
    int selected          = 126;
    if (magnitude < 448.0f) {
        const int upper =
            std::lower_bound(codebook.begin(), codebook.end(), magnitude) - codebook.begin();
        if (upper == 0)
            selected = 0;
        else {
            const int lower        = upper - 1;
            const float low_error  = magnitude - codebook[lower],
                        high_error = codebook[upper] - magnitude;
            selected               = low_error < high_error   ? lower
                                     : high_error < low_error ? upper
                                                              : (lower % 2 == 0 ? lower : upper);
        }
    }
    return static_cast<std::uint8_t>(selected | (negative ? 128 : 0));
}

float decode_e2m1(std::uint8_t code) {
    constexpr std::array<float, 8> magnitude{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float value = magnitude.at(static_cast<std::size_t>(code & 0x07U));
    return (code & 0x08U) == 0 ? value : -value;
}

std::uint8_t encode_e2m1_rne_satfinite(float value) {
    const bool negative   = std::signbit(value);
    const float magnitude = std::abs(value);
    std::uint8_t selected = 7;
    if (magnitude < 6.0f) {
        for (std::uint8_t upper = 1; upper <= 7; ++upper) {
            const float upper_value = decode_e2m1(upper);
            if (upper_value < magnitude) continue;
            const std::uint8_t lower = static_cast<std::uint8_t>(upper - 1);
            const float lower_value  = decode_e2m1(lower);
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

struct HostCache {
    Geometry geometry;
    KvCacheStorage storage;
    std::int32_t max_context;
    std::int32_t logical_capacity; // Page-rounded populated prefix, independent of table capacity.
    std::vector<std::uint16_t> k_bf16;
    std::vector<std::uint16_t> v_fp16;
    std::vector<std::int8_t> k_i8;
    std::vector<std::int8_t> v_i8;
    std::vector<std::uint8_t> k_fp8;
    std::vector<std::uint8_t> v_fp8;
    std::vector<std::uint16_t> k_scale;
    std::vector<std::uint16_t> v_scale;
    std::vector<std::uint8_t> k_nvfp4;
    std::vector<std::uint8_t> v_nvfp4;
    std::vector<std::uint8_t> k_nvfp4_scale;
    std::vector<std::uint8_t> v_nvfp4_scale;
};

void encode_group(std::span<const float> source, std::size_t source_base,
                  std::vector<std::int8_t>& codes, std::size_t code_base,
                  std::vector<std::uint16_t>& scales, std::size_t scale_offset) {
    float absmax = 0.0f;
    for (std::int32_t i = 0; i < kQuantGroup; ++i) {
        absmax = std::max(absmax, std::abs(source[source_base + static_cast<std::size_t>(i)]));
    }

    const float unrounded_scale    = absmax / 127.0f;
    const std::uint16_t scale_bits = f32_to_f16_bits(unrounded_scale);
    const float stored_scale       = f16_bits_to_f32(scale_bits);
    const float inverse_scale      = stored_scale == 0.0f ? 0.0f : 1.0f / stored_scale;
    scales[scale_offset]           = scale_bits;
    for (std::int32_t i = 0; i < kQuantGroup; ++i) {
        std::int32_t code = 0;
        if (stored_scale != 0.0f) {
            const float scaled = source[source_base + static_cast<std::size_t>(i)] * inverse_scale;
            code               = std::clamp(round_even_to_i32(scaled), -127, 127);
        }
        codes[code_base + static_cast<std::size_t>(i)] = static_cast<std::int8_t>(code);
    }
}

void normalized_hadamard_d256(std::array<float, kHeadDim>& values) {
    for (std::int32_t stride = 1; stride < kHeadDim; stride *= 2) {
        for (std::int32_t base = 0; base < kHeadDim; base += 2 * stride) {
            for (std::int32_t offset = 0; offset < stride; ++offset) {
                const float low  = values[static_cast<std::size_t>(base + offset)];
                const float high = values[static_cast<std::size_t>(base + offset + stride)];
                values[static_cast<std::size_t>(base + offset)]          = low + high;
                values[static_cast<std::size_t>(base + offset + stride)] = low - high;
            }
        }
    }
    for (float& value : values) { value *= 0x1p-4f; }
}

void normalized_hadamard_d256(std::array<double, kHeadDim>& values) {
    static const auto matrix = [] {
        std::array<std::array<double, kHeadDim>, kHeadDim> result{};
        for (unsigned row = 0; row < kHeadDim; ++row)
            for (unsigned column = 0; column < kHeadDim; ++column)
                result[row][column] = (std::popcount(row & column) & 1) ? -0.0625 : 0.0625;
        return result;
    }();
    const auto input = values;
    for (int row = 0; row < kHeadDim; ++row) {
        double sum = 0.0;
        for (int column = 0; column < kHeadDim; ++column)
            sum += matrix[row][column] * input[column];
        values[row] = sum;
    }
}

void encode_nvfp4_rotated_row(std::span<const float> source, std::size_t source_base,
                              std::vector<std::uint8_t>& codes, std::size_t code_base,
                              std::vector<std::uint8_t>& scales, std::size_t scale_base) {
    std::array<float, kHeadDim> rotated{};
    for (std::int32_t d = 0; d < kHeadDim; ++d) {
        rotated[static_cast<std::size_t>(d)] = source[source_base + static_cast<std::size_t>(d)];
    }
    normalized_hadamard_d256(rotated);
    for (std::int32_t group = 0; group < kNvfp4QuantGroups; ++group) {
        const std::int32_t d0 = group * kNvfp4QuantGroup;
        float absmax          = 0.0f;
        for (std::int32_t i = 0; i < kNvfp4QuantGroup; ++i) {
            absmax = std::max(absmax, std::abs(rotated[static_cast<std::size_t>(d0 + i)]));
        }
        std::uint8_t scale_code = 0;
        float represented_scale = 0.0f;
        if (absmax != 0.0f) {
            const float bounded = std::clamp(absmax / 6.0f, std::ldexp(1.0f, -9), 448.0f);
            scale_code          = encode_e4m3fn_rne_satfinite(bounded);
            represented_scale   = decode_e4m3fn(scale_code);
        }
        scales[scale_base + static_cast<std::size_t>(group)] = scale_code;
        for (std::int32_t pair = 0; pair < kNvfp4QuantGroup / 2; ++pair) {
            const std::int32_t low_d  = d0 + 2 * pair;
            const std::int32_t high_d = low_d + 1;
            const std::uint8_t low =
                represented_scale == 0.0f
                    ? 0
                    : encode_e2m1_rne_satfinite(rotated[static_cast<std::size_t>(low_d)] /
                                                represented_scale);
            const std::uint8_t high =
                represented_scale == 0.0f
                    ? 0
                    : encode_e2m1_rne_satfinite(rotated[static_cast<std::size_t>(high_d)] /
                                                represented_scale);
            codes[code_base + static_cast<std::size_t>(group * 8 + pair)] =
                static_cast<std::uint8_t>(low | (high << 4));
        }
    }
}

void encode_fp8_row(const std::array<float, kHeadDim>& values, std::vector<std::uint8_t>& codes,
                    std::size_t code_base, std::vector<std::uint16_t>& scales,
                    std::size_t scale_offset) {
    float absmax = 0.0f;
    for (const float value : values) absmax = std::max(absmax, std::abs(value));
    std::uint16_t scale_bits = 0;
    float represented_scale  = 0.0f;
    if (absmax != 0.0f) {
        const float raw_scale = absmax / 448.0f;
        scale_bits        = f32_to_f16_bits(std::clamp(raw_scale, std::ldexp(1.0f, -24), 65504.0f));
        represented_scale = f16_bits_to_f32(scale_bits);
    }
    scales[scale_offset]   = scale_bits;
    const float reciprocal = represented_scale == 0.0f ? 0.0f : 1.0f / represented_scale;
    for (std::int32_t d = 0; d < kHeadDim; ++d) {
        codes[code_base + static_cast<std::size_t>(d)] =
            represented_scale == 0.0f
                ? 0
                : encode_e4m3fn_rne_satfinite(values[static_cast<std::size_t>(d)] * reciprocal);
    }
}

void encode_fp8_rotated_row(std::span<const float> source, std::size_t source_base,
                            std::vector<std::uint8_t>& codes, std::size_t code_base,
                            std::vector<std::uint16_t>& scales, std::size_t scale_offset) {
    std::array<float, kHeadDim> rotated{};
    for (std::int32_t d = 0; d < kHeadDim; ++d) {
        rotated[static_cast<std::size_t>(d)] = source[source_base + static_cast<std::size_t>(d)];
    }
    normalized_hadamard_d256(rotated);
    encode_fp8_row(rotated, codes, code_base, scales, scale_offset);
}

void encode_rotated_key_row(std::span<const float> source, std::size_t source_base,
                            std::vector<std::int8_t>& codes, std::size_t code_base,
                            std::vector<std::uint16_t>& scales, std::size_t scale_base) {
    std::array<float, kHeadDim> rotated{};
    for (std::int32_t d = 0; d < kHeadDim; ++d) {
        rotated[static_cast<std::size_t>(d)] = source[source_base + static_cast<std::size_t>(d)];
    }
    normalized_hadamard_d256(rotated);
    for (std::int32_t group = 0; group < kQuantGroups; ++group) {
        const std::size_t d = static_cast<std::size_t>(group * kQuantGroup);
        encode_group(rotated, d, codes, code_base + d, scales,
                     scale_base + static_cast<std::size_t>(group));
    }
}

// make_cache encodes its rows with for_each_cache_row: each row writes only its own codes and
// scales, so the bytes do not depend on the workers (encoding every row of a max-context cache on
// one thread was most of the softmax_attention runs' time, make_cache in 27 of 40 stack samples).
HostCache make_cache(const Geometry& geometry, KvCacheStorage storage, std::int32_t max_context,
                     std::uint32_t seed, float qk_amplitude = 0.25f) {
    const std::int32_t logical_capacity = align_up_page(max_context);
    const std::size_t elements          = cache_elements(geometry, logical_capacity);
    // K and V draw from their own seeded generators, so they draw on two threads.
    std::vector<float> logical_k, logical_v;
    parallel_ranges(2, 1, [&](std::int64_t first, std::int64_t last) {
        for (auto plane = first; plane < last; ++plane)
            if (plane == 0)
                logical_k = make_bf16_values(elements, seed, -qk_amplitude, qk_amplitude);
            else
                logical_v = make_bf16_values(elements, seed + 1u, -1.0f, 1.0f);
    });

    HostCache cache{geometry, storage, max_context, logical_capacity};
    if (storage == KvCacheStorage::BFloat16) {
        cache.k_bf16 = to_bf16_bits(logical_k);
        cache.v_fp16 = to_f16_bits(logical_v);
        return cache;
    }

    if (storage == KvCacheStorage::Nvfp4Group16) {
        const std::size_t code_elements =
            static_cast<std::size_t>(kNvfp4CodeBytes) * logical_capacity * geometry.kv_heads;
        const std::size_t scale_elements =
            static_cast<std::size_t>(kNvfp4QuantGroups) * logical_capacity * geometry.kv_heads;
        cache.k_nvfp4.assign(code_elements, 0);
        cache.v_nvfp4.assign(code_elements, 0);
        cache.k_nvfp4_scale.assign(scale_elements, 0);
        cache.v_nvfp4_scale.assign(scale_elements, 0);
        for_each_cache_row(
            geometry.kv_heads, logical_capacity, [&](std::int32_t head, std::int32_t position) {
                const std::size_t source =
                    cache_index(geometry, logical_capacity, head, position, 0);
                const std::size_t code  = logical_plane_index(kNvfp4CodeBytes, geometry,
                                                              logical_capacity, head, position, 0);
                const std::size_t scale = logical_plane_index(kNvfp4QuantGroups, geometry,
                                                              logical_capacity, head, position, 0);
                encode_nvfp4_rotated_row(logical_k, source, cache.k_nvfp4, code,
                                         cache.k_nvfp4_scale, scale);
                encode_nvfp4_rotated_row(logical_v, source, cache.v_nvfp4, code,
                                         cache.v_nvfp4_scale, scale);
            });
        return cache;
    }

    if (storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        const std::size_t fp8_scales = fp8_scale_elements(geometry, logical_capacity);
        const std::size_t v_codes =
            static_cast<std::size_t>(kNvfp4CodeBytes) * logical_capacity * geometry.kv_heads;
        const std::size_t v_scales =
            static_cast<std::size_t>(kNvfp4QuantGroups) * logical_capacity * geometry.kv_heads;
        cache.k_fp8.assign(elements, 0);
        cache.k_scale.assign(fp8_scales, 0);
        cache.v_nvfp4.assign(v_codes, 0);
        cache.v_nvfp4_scale.assign(v_scales, 0);
        for_each_cache_row(
            geometry.kv_heads, logical_capacity, [&](std::int32_t head, std::int32_t position) {
                const std::size_t source =
                    cache_index(geometry, logical_capacity, head, position, 0);
                const std::size_t k_scale =
                    fp8_scale_index(geometry, logical_capacity, head, position);
                const std::size_t v_code  = logical_plane_index(kNvfp4CodeBytes, geometry,
                                                                logical_capacity, head, position, 0);
                const std::size_t v_scale = logical_plane_index(
                    kNvfp4QuantGroups, geometry, logical_capacity, head, position, 0);
                encode_fp8_rotated_row(logical_k, source, cache.k_fp8, source, cache.k_scale,
                                       k_scale);
                encode_nvfp4_rotated_row(logical_v, source, cache.v_nvfp4, v_code,
                                         cache.v_nvfp4_scale, v_scale);
            });
        return cache;
    }

    const std::size_t scales = storage == KvCacheStorage::Int8Group64
                                   ? scale_elements(geometry, logical_capacity)
                                   : fp8_scale_elements(geometry, logical_capacity);
    cache.k_scale.assign(scales, 0);
    cache.v_scale.assign(scales, 0);
    if (storage == KvCacheStorage::Fp8E4M3Row256) {
        cache.k_fp8.assign(elements, 0);
        cache.v_fp8.assign(elements, 0);
        for_each_cache_row(
            geometry.kv_heads, logical_capacity, [&](std::int32_t head, std::int32_t position) {
                const std::size_t code = cache_index(geometry, logical_capacity, head, position, 0);
                const std::size_t scale =
                    fp8_scale_index(geometry, logical_capacity, head, position);
                encode_fp8_rotated_row(logical_k, code, cache.k_fp8, code, cache.k_scale, scale);
                std::array<float, kHeadDim> v_row{};
                for (std::int32_t d = 0; d < kHeadDim; ++d) {
                    v_row[static_cast<std::size_t>(d)] =
                        logical_v[code + static_cast<std::size_t>(d)];
                }
                encode_fp8_row(v_row, cache.v_fp8, code, cache.v_scale, scale);
            });
        return cache;
    }

    cache.k_i8.assign(elements, 0);
    cache.v_i8.assign(elements, 0);
    for_each_cache_row(
        geometry.kv_heads, logical_capacity, [&](std::int32_t head, std::int32_t position) {
            const std::size_t code  = cache_index(geometry, logical_capacity, head, position, 0);
            const std::size_t scale = scale_index(geometry, logical_capacity, head, position, 0);
            encode_rotated_key_row(logical_k, code, cache.k_i8, code, cache.k_scale, scale);
            for (std::int32_t group = 0; group < kQuantGroups; ++group) {
                const std::int32_t d = group * kQuantGroup;
                const std::size_t group_code =
                    cache_index(geometry, logical_capacity, head, position, d);
                const std::size_t group_scale =
                    scale_index(geometry, logical_capacity, head, position, group);
                encode_group(logical_v, group_code, cache.v_i8, group_code, cache.v_scale,
                             group_scale);
            }
        });
    return cache;
}

void append_cache(HostCache& cache, const std::vector<float>& k, const std::vector<float>& v,
                  const std::vector<std::int32_t>& positions) {
    const Geometry& geometry = cache.geometry;
    for (std::int32_t token = 0; token < static_cast<std::int32_t>(positions.size()); ++token) {
        const std::int32_t position = positions[static_cast<std::size_t>(token)];
        for (std::int32_t head = 0; head < geometry.kv_heads; ++head) {
            if (cache.storage == KvCacheStorage::BFloat16) {
                for (std::int32_t d = 0; d < kHeadDim; ++d) {
                    const std::size_t source = kv_input_index(geometry, head, d, token);
                    const std::size_t target =
                        cache_index(geometry, cache.logical_capacity, head, position, d);
                    cache.k_bf16[target] = f32_to_bf16(k[source]);
                    cache.v_fp16[target] = f32_to_f16_bits(v[source]);
                }
                continue;
            }

            const std::size_t source = kv_input_index(geometry, head, 0, token);
            const std::size_t target =
                cache_index(geometry, cache.logical_capacity, head, position, 0);
            if (cache.storage == KvCacheStorage::Nvfp4Group16) {
                const std::size_t code = logical_plane_index(
                    kNvfp4CodeBytes, geometry, cache.logical_capacity, head, position, 0);
                const std::size_t scale = logical_plane_index(
                    kNvfp4QuantGroups, geometry, cache.logical_capacity, head, position, 0);
                encode_nvfp4_rotated_row(k, source, cache.k_nvfp4, code, cache.k_nvfp4_scale,
                                         scale);
                encode_nvfp4_rotated_row(v, source, cache.v_nvfp4, code, cache.v_nvfp4_scale,
                                         scale);
                continue;
            }
            if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
                const std::size_t k_scale =
                    fp8_scale_index(geometry, cache.logical_capacity, head, position);
                const std::size_t v_code = logical_plane_index(
                    kNvfp4CodeBytes, geometry, cache.logical_capacity, head, position, 0);
                const std::size_t v_scale = logical_plane_index(
                    kNvfp4QuantGroups, geometry, cache.logical_capacity, head, position, 0);
                encode_fp8_rotated_row(k, source, cache.k_fp8, target, cache.k_scale, k_scale);
                encode_nvfp4_rotated_row(v, source, cache.v_nvfp4, v_code, cache.v_nvfp4_scale,
                                         v_scale);
                continue;
            }
            if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
                const std::size_t scale =
                    fp8_scale_index(geometry, cache.logical_capacity, head, position);
                encode_fp8_rotated_row(k, source, cache.k_fp8, target, cache.k_scale, scale);
                std::array<float, kHeadDim> v_row{};
                for (std::int32_t d = 0; d < kHeadDim; ++d) {
                    v_row[static_cast<std::size_t>(d)] =
                        v[kv_input_index(geometry, head, d, token)];
                }
                encode_fp8_row(v_row, cache.v_fp8, target, cache.v_scale, scale);
                continue;
            }
            const std::size_t scale =
                scale_index(geometry, cache.logical_capacity, head, position, 0);
            encode_rotated_key_row(k, source, cache.k_i8, target, cache.k_scale, scale);
            for (std::int32_t group = 0; group < kQuantGroups; ++group) {
                const std::int32_t d           = group * kQuantGroup;
                const std::size_t group_source = kv_input_index(geometry, head, d, token);
                const std::size_t group_target =
                    cache_index(geometry, cache.logical_capacity, head, position, d);
                const std::size_t group_scale =
                    scale_index(geometry, cache.logical_capacity, head, position, group);
                encode_group(v, group_source, cache.v_i8, group_target, cache.v_scale, group_scale);
            }
        }
    }
}

double cache_value(const HostCache& cache, bool key, int head, int position, int d) {
    const std::size_t row   = std::size_t(head) * cache.logical_capacity + position;
    const std::size_t index = row * kHeadDim + d;
    if (cache.storage == KvCacheStorage::BFloat16)
        return key ? double(bf16_to_f32(cache.k_bf16[index]))
                   : double(f16_bits_to_f32(cache.v_fp16[index]));
    if (cache.storage == KvCacheStorage::Int8Group64) {
        const auto& codes  = key ? cache.k_i8 : cache.v_i8;
        const auto& scales = key ? cache.k_scale : cache.v_scale;
        return double(codes[index]) *
               double(f16_bits_to_f32(scales[row * kQuantGroups + d / kQuantGroup]));
    }
    if (cache.storage == KvCacheStorage::Fp8E4M3Row256 ||
        (key && cache.storage == KvCacheStorage::Fp8KeyNvfp4Value)) {
        const auto& codes  = key ? cache.k_fp8 : cache.v_fp8;
        const auto& scales = key ? cache.k_scale : cache.v_scale;
        return double(decode_e4m3fn(codes[index])) * double(f16_bits_to_f32(scales[row]));
    }
    const auto& codes  = key ? cache.k_nvfp4 : cache.v_nvfp4;
    const auto& scales = key ? cache.k_nvfp4_scale : cache.v_nvfp4_scale;
    const auto byte    = codes[row * kNvfp4CodeBytes + d / 2];
    const auto code    = (d & 1) ? byte >> 4 : byte & 15;
    return double(decode_e2m1(code)) *
           double(decode_e4m3fn(scales[row * kNvfp4QuantGroups + d / kNvfp4QuantGroup]));
}

// A token sees the keys to its position; with `places`, those before its place and its own.
std::vector<double> ideal_attention(const std::vector<float>& q, const HostCache& cache,
                                    const std::vector<std::int32_t>& positions,
                                    const std::vector<std::int32_t>& places = {}) {
    const Geometry& geometry = cache.geometry;
    const int tokens = positions.size(), visible = positions.back() + 1;
    const bool rotate_q = cache.storage != KvCacheStorage::BFloat16;
    const bool rotate_v = cache.storage == KvCacheStorage::Nvfp4Group16 ||
                          cache.storage == KvCacheStorage::Fp8KeyNvfp4Value;
    std::vector<double> query(q.begin(), q.end()), output(q.size());
    // Each (token, query head) row rotates on its own; rows split over workers.
    const auto rotate_rows = [&](const auto& read, std::vector<double>& target) {
        parallel_ranges(std::int64_t(tokens) * geometry.q_heads, 64,
                        [&](std::int64_t first, std::int64_t last) {
                            for (auto r = first; r < last; ++r) {
                                const int token = int(r / geometry.q_heads);
                                const int head  = int(r % geometry.q_heads);
                                std::array<double, kHeadDim> row{};
                                for (int d = 0; d < kHeadDim; ++d)
                                    row[d] = read(q_index(geometry, head, d, token));
                                normalized_hadamard_d256(row);
                                for (int d = 0; d < kHeadDim; ++d)
                                    target[q_index(geometry, head, d, token)] = row[d];
                            }
                        });
    };
    if (rotate_q) rotate_rows([&](std::size_t i) { return double(q[i]); }, query);
    // Decode the persistent public representation once. No private Q quantization, staging
    // casts, partial rounding or inverse-transform materialization enters this oracle.
    const auto index = [&](int d, int head, int pos) {
        return std::size_t(d) + kHeadDim * (std::size_t(pos) + std::size_t(visible) * head);
    };
    std::vector<double> keys(std::size_t(visible) * geometry.kv_heads * kHeadDim),
        values(keys.size());
    for_each_cache_row(geometry.kv_heads, visible, [&](int head, int pos) {
        for (int d = 0; d < kHeadDim; ++d) {
            keys[index(d, head, pos)]   = cache_value(cache, true, head, pos, d);
            values[index(d, head, pos)] = cache_value(cache, false, head, pos, d);
        }
    });
    // Amortize thread startup with enough dot-product work per worker; parallel rows retain each
    // FP64 sum's original order.
    constexpr std::int64_t kProductsPerWorker = 1 << 20;
    const auto products = static_cast<std::int64_t>(tokens) * geometry.q_heads * visible * kHeadDim;
    const int workers   = static_cast<int>(std::min<std::int64_t>(
        host_workers(), std::max<std::int64_t>(1, products / kProductsPerWorker)));
    naive_dense_softmax_attention(
        op_geometry(geometry), tokens, visible, double(kAttentionScale),
        [&](int d, int head, int token) { return query[q_index(geometry, head, d, token)]; },
        [&](int d, int head, int pos) { return keys[index(d, head, pos)]; },
        [&](int d, int head, int pos) { return values[index(d, head, pos)]; },
        [&](int token, int pos) {
            return places.empty() ? pos <= positions[token]
                                  : pos < places[token] || pos == positions[token];
        },
        [&](int d, int head, int token, double value) {
            output[q_index(geometry, head, d, token)] = value;
        },
        workers);
    // In place: a row reads only its own elements before it writes them.
    if (rotate_v) rotate_rows([&](std::size_t i) { return output[i]; }, output);
    return output;
}

template <typename T>
std::vector<T> copy_from_guarded(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<T> values(count);
    buffer.copy_to_host(values.data(), values.size() * sizeof(T));
    return values;
}

class DeviceCache {
public:
    // The table reserves the execution envelope; only the populated prefix owns physical pages.
    // Future entries remain invalid, just as in a growing paged cache.
    DeviceCache(const HostCache& cache, MappingPattern mapping, std::int32_t table_capacity)
        : geometry_(cache.geometry), storage_(cache.storage), layout_(test_cache_layout(storage_)),
          max_context_(cache.max_context), logical_capacity_(cache.logical_capacity),
          logical_pages_(align_up_page(std::max(logical_capacity_, table_capacity)) /
                         kPagedKVPageSize),
          physical_pages_(physical_page_count(logical_capacity_ / kPagedKVPageSize, mapping)),
          block_table_host_(
              make_block_table(logical_capacity_ / kPagedKVPageSize, logical_pages_, mapping)),
          k_code_elements_(
              physical_plane_elements(layout_.key.code_extent, geometry_, physical_pages_)),
          v_code_elements_(
              physical_plane_elements(layout_.value.code_extent, geometry_, physical_pages_)),
          k_scale_elements_(
              physical_plane_elements(layout_.key.scale_extent, geometry_, physical_pages_)),
          v_scale_elements_(
              physical_plane_elements(layout_.value.scale_extent, geometry_, physical_pages_)),
          k_(k_code_elements_ * dtype_size(layout_.key.code_dtype)),
          v_(v_code_elements_ * dtype_size(layout_.value.code_dtype)),
          k_scale_(layout_.key.scale_extent == 0
                       ? 1
                       : k_scale_elements_ * dtype_size(layout_.key.scale_dtype)),
          v_scale_(layout_.value.scale_extent == 0
                       ? 1
                       : v_scale_elements_ * dtype_size(layout_.value.scale_dtype)),
          block_table_(block_table_host_.size() * sizeof(std::int32_t)) {
        block_table_.copy_from_host(block_table_host_.data(),
                                    block_table_host_.size() * sizeof(std::int32_t));
        if (storage_ == KvCacheStorage::BFloat16) {
            const auto k_physical =
                scatter_paged(cache.k_bf16, kHeadDim, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto v_physical =
                scatter_paged(cache.v_fp16, kHeadDim, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            k_.copy_from_host(k_physical.data(), k_physical.size() * sizeof(std::uint16_t));
            v_.copy_from_host(v_physical.data(), v_physical.size() * sizeof(std::uint16_t));
        } else if (storage_ == KvCacheStorage::Int8Group64) {
            const auto k_physical =
                scatter_paged(cache.k_i8, kHeadDim, geometry_, logical_capacity_, block_table_host_,
                              physical_pages_);
            const auto v_physical =
                scatter_paged(cache.v_i8, kHeadDim, geometry_, logical_capacity_, block_table_host_,
                              physical_pages_);
            const auto ks_physical =
                scatter_paged(cache.k_scale, kQuantGroups, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto vs_physical =
                scatter_paged(cache.v_scale, kQuantGroups, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            k_.copy_from_host(k_physical.data(), k_physical.size() * sizeof(std::int8_t));
            v_.copy_from_host(v_physical.data(), v_physical.size() * sizeof(std::int8_t));
            k_scale_.copy_from_host(ks_physical.data(), ks_physical.size() * sizeof(std::uint16_t));
            v_scale_.copy_from_host(vs_physical.data(), vs_physical.size() * sizeof(std::uint16_t));
        } else if (storage_ == KvCacheStorage::Fp8E4M3Row256) {
            const auto k_physical =
                scatter_paged(cache.k_fp8, kHeadDim, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto v_physical =
                scatter_paged(cache.v_fp8, kHeadDim, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto ks_physical =
                scatter_paged(cache.k_scale, kFp8QuantGroups, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto vs_physical =
                scatter_paged(cache.v_scale, kFp8QuantGroups, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            k_.copy_from_host(k_physical.data(), k_physical.size());
            v_.copy_from_host(v_physical.data(), v_physical.size());
            k_scale_.copy_from_host(ks_physical.data(), ks_physical.size() * sizeof(std::uint16_t));
            v_scale_.copy_from_host(vs_physical.data(), vs_physical.size() * sizeof(std::uint16_t));
        } else if (storage_ == KvCacheStorage::Fp8KeyNvfp4Value) {
            const auto k_physical =
                scatter_paged(cache.k_fp8, kHeadDim, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto v_physical =
                scatter_paged(cache.v_nvfp4, kNvfp4CodeBytes, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto ks_physical =
                scatter_paged(cache.k_scale, kFp8QuantGroups, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto vs_physical =
                scatter_paged(cache.v_nvfp4_scale, kNvfp4QuantGroups, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            k_.copy_from_host(k_physical.data(), k_physical.size());
            v_.copy_from_host(v_physical.data(), v_physical.size());
            k_scale_.copy_from_host(ks_physical.data(), ks_physical.size() * sizeof(std::uint16_t));
            v_scale_.copy_from_host(vs_physical.data(), vs_physical.size());
        } else {
            const auto k_physical =
                scatter_paged(cache.k_nvfp4, kNvfp4CodeBytes, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto v_physical =
                scatter_paged(cache.v_nvfp4, kNvfp4CodeBytes, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto ks_physical =
                scatter_paged(cache.k_nvfp4_scale, kNvfp4QuantGroups, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            const auto vs_physical =
                scatter_paged(cache.v_nvfp4_scale, kNvfp4QuantGroups, geometry_, logical_capacity_,
                              block_table_host_, physical_pages_);
            k_.copy_from_host(k_physical.data(), k_physical.size());
            v_.copy_from_host(v_physical.data(), v_physical.size());
            k_scale_.copy_from_host(ks_physical.data(), ks_physical.size());
            v_scale_.copy_from_host(vs_physical.data(), vs_physical.size());
        }
    }

    PagedKVLayerView view() {
        PagedKVLayerView result;
        result.k_pages = Tensor(
            k_.data(), layout_.key.code_dtype,
            {layout_.key.code_extent, kPagedKVPageSize, geometry_.kv_heads, physical_pages_});
        result.v_pages = Tensor(
            v_.data(), layout_.value.code_dtype,
            {layout_.value.code_extent, kPagedKVPageSize, geometry_.kv_heads, physical_pages_});
        result.block_table  = Tensor(block_table_.data(), DType::I32, {logical_pages_});
        result.num_kv_heads = geometry_.kv_heads;
        result.head_dim     = kHeadDim;
        result.storage      = storage_;
        if (layout_.key.scale_extent != 0) {
            result.k_scale_pages = Tensor(
                k_scale_.data(), layout_.key.scale_dtype,
                {layout_.key.scale_extent, kPagedKVPageSize, geometry_.kv_heads, physical_pages_});
        }
        if (layout_.value.scale_extent != 0) {
            result.v_scale_pages = Tensor(v_scale_.data(), layout_.value.scale_dtype,
                                          {layout_.value.scale_extent, kPagedKVPageSize,
                                           geometry_.kv_heads, physical_pages_});
        }
        return result;
    }

    PagedKVBatchLayerView batch_view() {
        const PagedKVLayerView direct = view();
        return {
            .k_pages       = direct.k_pages,
            .v_pages       = direct.v_pages,
            .k_scale_pages = direct.k_scale_pages,
            .v_scale_pages = direct.v_scale_pages,
            .block_tables  = direct.block_table.view({logical_pages_, 1}),
            .head_dim      = direct.head_dim,
            .num_kv_heads  = direct.num_kv_heads,
            .storage       = direct.storage,
        };
    }

    HostCache snapshot() const {
        HostCache cache{geometry_, storage_, max_context_, logical_capacity_};
        if (storage_ == KvCacheStorage::BFloat16) {
            const auto k_physical = copy_from_guarded<std::uint16_t>(k_, k_code_elements_);
            const auto v_physical = copy_from_guarded<std::uint16_t>(v_, v_code_elements_);
            cache.k_bf16          = gather_paged<std::uint16_t>(k_physical, kHeadDim, geometry_,
                                                                logical_capacity_, block_table_host_);
            cache.v_fp16          = gather_paged<std::uint16_t>(v_physical, kHeadDim, geometry_,
                                                                logical_capacity_, block_table_host_);
        } else if (storage_ == KvCacheStorage::Int8Group64) {
            const auto k_physical  = copy_from_guarded<std::int8_t>(k_, k_code_elements_);
            const auto v_physical  = copy_from_guarded<std::int8_t>(v_, v_code_elements_);
            const auto ks_physical = copy_from_guarded<std::uint16_t>(k_scale_, k_scale_elements_);
            const auto vs_physical = copy_from_guarded<std::uint16_t>(v_scale_, v_scale_elements_);
            cache.k_i8             = gather_paged<std::int8_t>(k_physical, kHeadDim, geometry_,
                                                               logical_capacity_, block_table_host_);
            cache.v_i8             = gather_paged<std::int8_t>(v_physical, kHeadDim, geometry_,
                                                               logical_capacity_, block_table_host_);
            cache.k_scale = gather_paged<std::uint16_t>(ks_physical, kQuantGroups, geometry_,
                                                        logical_capacity_, block_table_host_);
            cache.v_scale = gather_paged<std::uint16_t>(vs_physical, kQuantGroups, geometry_,
                                                        logical_capacity_, block_table_host_);
        } else if (storage_ == KvCacheStorage::Fp8E4M3Row256) {
            const auto k_physical  = copy_from_guarded<std::uint8_t>(k_, k_code_elements_);
            const auto v_physical  = copy_from_guarded<std::uint8_t>(v_, v_code_elements_);
            const auto ks_physical = copy_from_guarded<std::uint16_t>(k_scale_, k_scale_elements_);
            const auto vs_physical = copy_from_guarded<std::uint16_t>(v_scale_, v_scale_elements_);
            cache.k_fp8            = gather_paged<std::uint8_t>(k_physical, kHeadDim, geometry_,
                                                                logical_capacity_, block_table_host_);
            cache.v_fp8            = gather_paged<std::uint8_t>(v_physical, kHeadDim, geometry_,
                                                                logical_capacity_, block_table_host_);
            cache.k_scale = gather_paged<std::uint16_t>(ks_physical, kFp8QuantGroups, geometry_,
                                                        logical_capacity_, block_table_host_);
            cache.v_scale = gather_paged<std::uint16_t>(vs_physical, kFp8QuantGroups, geometry_,
                                                        logical_capacity_, block_table_host_);
        } else if (storage_ == KvCacheStorage::Fp8KeyNvfp4Value) {
            const auto k_physical  = copy_from_guarded<std::uint8_t>(k_, k_code_elements_);
            const auto v_physical  = copy_from_guarded<std::uint8_t>(v_, v_code_elements_);
            const auto ks_physical = copy_from_guarded<std::uint16_t>(k_scale_, k_scale_elements_);
            const auto vs_physical = copy_from_guarded<std::uint8_t>(v_scale_, v_scale_elements_);
            cache.k_fp8            = gather_paged<std::uint8_t>(k_physical, kHeadDim, geometry_,
                                                                logical_capacity_, block_table_host_);
            cache.v_nvfp4 = gather_paged<std::uint8_t>(v_physical, kNvfp4CodeBytes, geometry_,
                                                       logical_capacity_, block_table_host_);
            cache.k_scale = gather_paged<std::uint16_t>(ks_physical, kFp8QuantGroups, geometry_,
                                                        logical_capacity_, block_table_host_);
            cache.v_nvfp4_scale = gather_paged<std::uint8_t>(
                vs_physical, kNvfp4QuantGroups, geometry_, logical_capacity_, block_table_host_);
        } else {
            const auto k_physical  = copy_from_guarded<std::uint8_t>(k_, k_code_elements_);
            const auto v_physical  = copy_from_guarded<std::uint8_t>(v_, v_code_elements_);
            const auto ks_physical = copy_from_guarded<std::uint8_t>(k_scale_, k_scale_elements_);
            const auto vs_physical = copy_from_guarded<std::uint8_t>(v_scale_, v_scale_elements_);
            cache.k_nvfp4       = gather_paged<std::uint8_t>(k_physical, kNvfp4CodeBytes, geometry_,
                                                             logical_capacity_, block_table_host_);
            cache.v_nvfp4       = gather_paged<std::uint8_t>(v_physical, kNvfp4CodeBytes, geometry_,
                                                             logical_capacity_, block_table_host_);
            cache.k_nvfp4_scale = gather_paged<std::uint8_t>(
                ks_physical, kNvfp4QuantGroups, geometry_, logical_capacity_, block_table_host_);
            cache.v_nvfp4_scale = gather_paged<std::uint8_t>(
                vs_physical, kNvfp4QuantGroups, geometry_, logical_capacity_, block_table_host_);
        }
        return cache;
    }

    int verify_guards(const std::string& label) const {
        int failures = 0;
        failures += k_.verify_guards((label + " cache-k").c_str());
        failures += v_.verify_guards((label + " cache-v").c_str());
        if (layout_.key.scale_extent != 0) {
            failures += k_scale_.verify_guards((label + " cache-k-scale").c_str());
        }
        if (layout_.value.scale_extent != 0) {
            failures += v_scale_.verify_guards((label + " cache-v-scale").c_str());
        }
        failures += block_table_.verify_guards((label + " block-table").c_str());
        failures +=
            verify_exact((label + " block-table unchanged").c_str(),
                         copy_from_guarded<std::int32_t>(block_table_, block_table_host_.size()),
                         block_table_host_);
        return failures;
    }

private:
    Geometry geometry_;
    KvCacheStorage storage_;
    TestCacheLayout layout_;
    std::int32_t max_context_;
    std::int32_t logical_capacity_;
    std::int32_t logical_pages_;
    std::int32_t physical_pages_;
    std::vector<std::int32_t> block_table_host_;
    std::size_t k_code_elements_;
    std::size_t v_code_elements_;
    std::size_t k_scale_elements_;
    std::size_t v_scale_elements_;
    GuardedDeviceBuffer k_;
    GuardedDeviceBuffer v_;
    GuardedDeviceBuffer k_scale_;
    GuardedDeviceBuffer v_scale_;
    GuardedDeviceBuffer block_table_;
};

class BatchDeviceCache {
public:
    BatchDeviceCache(std::span<const HostCache> rows, MappingPattern mapping,
                     std::int32_t table_capacity)
        : geometry_(rows.front().geometry), storage_(rows.front().storage),
          layout_(test_cache_layout(storage_)), rows_(rows.size()),
          logical_capacity_(rows.front().logical_capacity),
          logical_pages_(align_up_page(std::max(logical_capacity_, table_capacity)) /
                         kPagedKVPageSize),
          physical_pages_(
              mapping == MappingPattern::Fragmented
                  ? 2 * static_cast<std::int32_t>(rows_) * (logical_capacity_ / kPagedKVPageSize) +
                        1
                  : static_cast<std::int32_t>(rows_) * (logical_capacity_ / kPagedKVPageSize)),
          block_tables_host_(rows_ * static_cast<std::size_t>(logical_pages_), -1),
          k_code_elements_(
              physical_plane_elements(layout_.key.code_extent, geometry_, physical_pages_)),
          v_code_elements_(
              physical_plane_elements(layout_.value.code_extent, geometry_, physical_pages_)),
          k_scale_elements_(
              physical_plane_elements(layout_.key.scale_extent, geometry_, physical_pages_)),
          v_scale_elements_(
              physical_plane_elements(layout_.value.scale_extent, geometry_, physical_pages_)),
          k_(k_code_elements_ * dtype_size(layout_.key.code_dtype)),
          v_(v_code_elements_ * dtype_size(layout_.value.code_dtype)),
          k_scale_(layout_.key.scale_extent == 0
                       ? 1
                       : k_scale_elements_ * dtype_size(layout_.key.scale_dtype)),
          v_scale_(layout_.value.scale_extent == 0
                       ? 1
                       : v_scale_elements_ * dtype_size(layout_.value.scale_dtype)),
          block_tables_(block_tables_host_.size() * sizeof(std::int32_t)) {
        for (std::size_t row = 0; row < rows_; ++row) {
            const HostCache& cache = rows[row];
            if (cache.geometry.q_heads != geometry_.q_heads ||
                cache.geometry.kv_heads != geometry_.kv_heads || cache.storage != storage_ ||
                cache.logical_capacity != logical_capacity_) {
                throw std::invalid_argument("batch cache rows must share one physical geometry");
            }
            for (std::int32_t logical = 0; logical < logical_capacity_ / kPagedKVPageSize;
                 ++logical) {
                const std::int32_t linear =
                    static_cast<std::int32_t>(row) * (logical_capacity_ / kPagedKVPageSize) +
                    logical;
                block_tables_host_[row * static_cast<std::size_t>(logical_pages_) + logical] =
                    mapping == MappingPattern::Fragmented ? 2 * linear + 1 : linear;
            }
        }
        block_tables_.copy_from_host(block_tables_host_.data(),
                                     block_tables_host_.size() * sizeof(std::int32_t));
        upload_rows(rows);
    }

    PagedKVBatchLayerView view() {
        PagedKVBatchLayerView result;
        result.k_pages = Tensor(
            k_.data(), layout_.key.code_dtype,
            {layout_.key.code_extent, kPagedKVPageSize, geometry_.kv_heads, physical_pages_});
        result.v_pages = Tensor(
            v_.data(), layout_.value.code_dtype,
            {layout_.value.code_extent, kPagedKVPageSize, geometry_.kv_heads, physical_pages_});
        result.block_tables = Tensor(block_tables_.data(), DType::I32,
                                     {logical_pages_, static_cast<std::int32_t>(rows_)});
        result.num_kv_heads = geometry_.kv_heads;
        result.head_dim     = kHeadDim;
        result.storage      = storage_;
        if (layout_.key.scale_extent != 0) {
            result.k_scale_pages = Tensor(
                k_scale_.data(), layout_.key.scale_dtype,
                {layout_.key.scale_extent, kPagedKVPageSize, geometry_.kv_heads, physical_pages_});
        }
        if (layout_.value.scale_extent != 0) {
            result.v_scale_pages = Tensor(v_scale_.data(), layout_.value.scale_dtype,
                                          {layout_.value.scale_extent, kPagedKVPageSize,
                                           geometry_.kv_heads, physical_pages_});
        }
        return result;
    }

    using Bytes = std::array<std::vector<std::uint8_t>, 4>;

    Bytes snapshot_bytes() const {
        return {copy_from_guarded<std::uint8_t>(k_, k_.bytes()),
                copy_from_guarded<std::uint8_t>(v_, v_.bytes()),
                copy_from_guarded<std::uint8_t>(k_scale_, k_scale_.bytes()),
                copy_from_guarded<std::uint8_t>(v_scale_, v_scale_.bytes())};
    }

    void copy_from(const BatchDeviceCache& source) {
        const std::array<const GuardedDeviceBuffer*, 4> from{&source.k_, &source.v_,
                                                             &source.k_scale_, &source.v_scale_};
        const std::array<GuardedDeviceBuffer*, 4> to{&k_, &v_, &k_scale_, &v_scale_};
        for (int i = 0; i < 4; ++i)
            CUDA_CHECK(cudaMemcpy(to[i]->data(), from[i]->data(), to[i]->bytes(),
                                  cudaMemcpyDeviceToDevice));
    }

    // Overwrites every byte of every plane of pool row `lane` from `first_position` to the end of
    // its logical capacity: the part of the row no request has written yet.
    void poison_from(int lane, int first_position, std::uint8_t byte) {
        const std::array<GuardedDeviceBuffer*, 4> planes{&k_, &v_, &k_scale_, &v_scale_};
        const std::array<std::size_t, 4> row_bytes{
            layout_.key.code_extent * dtype_size(layout_.key.code_dtype),
            layout_.value.code_extent * dtype_size(layout_.value.code_dtype),
            layout_.key.scale_extent * dtype_size(layout_.key.scale_dtype),
            layout_.value.scale_extent * dtype_size(layout_.value.scale_dtype)};
        for (int plane = 0; plane < 4; ++plane) {
            if (row_bytes[plane] == 0) continue;
            auto host = copy_from_guarded<std::uint8_t>(*planes[plane], planes[plane]->bytes());
            for (int pos = first_position; pos < logical_capacity_; ++pos) {
                const int page = block_tables_host_[static_cast<std::size_t>(lane) * logical_pages_ +
                                                    pos / kPagedKVPageSize];
                for (int h = 0; h < geometry_.kv_heads; ++h) {
                    const std::size_t first =
                        paged_index(1, geometry_, page, h, pos, 0) * row_bytes[plane];
                    std::fill_n(host.begin() + static_cast<std::ptrdiff_t>(first), row_bytes[plane],
                                byte);
                }
            }
            planes[plane]->copy_from_host(host.data(), host.size());
        }
    }

    PagedKVLayerView single_view(int row) {
        auto batch = view();
        return {.k_pages       = batch.k_pages,
                .v_pages       = batch.v_pages,
                .k_scale_pages = batch.k_scale_pages,
                .v_scale_pages = batch.v_scale_pages,
                .block_table =
                    Tensor(static_cast<std::int32_t*>(block_tables_.data()) + row * logical_pages_,
                           DType::I32, {logical_pages_}),
                .head_dim     = kHeadDim,
                .num_kv_heads = geometry_.kv_heads,
                .storage      = storage_};
    }

    int verify_untouched(const std::string& label, const Bytes& before,
                         std::span<const int> positions, std::span<const int> lanes,
                         std::span<const int> valid, int width) const {
        const auto after        = snapshot_bytes();
        const int physical_rows = physical_pages_ * geometry_.kv_heads * kPagedKVPageSize;
        std::vector<bool> writable(physical_rows, false);
        for (std::size_t b = 0; b < valid.size(); ++b)
            for (int j = 0; j < valid[b]; ++j) {
                const int pos = positions[b * width + j];
                const int page =
                    block_tables_host_[lanes[b] * logical_pages_ + pos / kPagedKVPageSize];
                for (int h = 0; h < geometry_.kv_heads; ++h)
                    writable[paged_index(1, geometry_, page, h, pos, 0)] = true;
            }
        const std::array<std::size_t, 4> row_bytes{
            layout_.key.code_extent * dtype_size(layout_.key.code_dtype),
            layout_.value.code_extent * dtype_size(layout_.value.code_dtype),
            layout_.key.scale_extent * dtype_size(layout_.key.scale_dtype),
            layout_.value.scale_extent * dtype_size(layout_.value.scale_dtype)};
        int failures = 0;
        for (int plane = 0; plane < 4; ++plane) {
            if (row_bytes[plane] == 0) {
                failures +=
                    verify_exact((label + " unused scale").c_str(), after[plane], before[plane]);
                continue;
            }
            for (int row = 0; row < physical_rows; ++row)
                if (!writable[row]) {
                    const auto first = std::size_t(row) * row_bytes[plane];
                    if (!std::equal(before[plane].begin() + first,
                                    before[plane].begin() + first + row_bytes[plane],
                                    after[plane].begin() + first)) {
                        std::cerr << label << ": unrelated cache bytes changed in plane " << plane
                                  << " row " << row << '\n';
                        ++failures;
                        break;
                    }
                }
        }
        return failures;
    }

    int verify(const std::string& label, std::span<const HostCache> expected) const {
        if (expected.size() != rows_) {
            std::cerr << label << ": expected cache row count mismatch\n";
            return 1;
        }
        int failures = 0;
        if (storage_ == KvCacheStorage::BFloat16) {
            std::vector<std::uint16_t> expected_k(k_code_elements_, 0);
            std::vector<std::uint16_t> expected_v(v_code_elements_, 0);
            scatter_bf16_rows(expected, expected_k, expected_v);
            failures +=
                verify_exact((label + " cache-k").c_str(),
                             copy_from_guarded<std::uint16_t>(k_, k_code_elements_), expected_k);
            failures +=
                verify_exact((label + " cache-v").c_str(),
                             copy_from_guarded<std::uint16_t>(v_, v_code_elements_), expected_v);
        } else if (storage_ == KvCacheStorage::Int8Group64) {
            std::vector<std::int8_t> expected_k(k_code_elements_, 0);
            std::vector<std::int8_t> expected_v(v_code_elements_, 0);
            std::vector<std::uint16_t> expected_ks(k_scale_elements_, 0);
            std::vector<std::uint16_t> expected_vs(v_scale_elements_, 0);
            for (std::size_t row = 0; row < rows_; ++row) {
                const std::span<const std::int32_t> table = row_table(row);
                scatter_paged_into(expected[row].k_i8, kHeadDim, geometry_, logical_capacity_,
                                   table, expected_k);
                scatter_paged_into(expected[row].v_i8, kHeadDim, geometry_, logical_capacity_,
                                   table, expected_v);
                scatter_paged_into(expected[row].k_scale, kQuantGroups, geometry_,
                                   logical_capacity_, table, expected_ks);
                scatter_paged_into(expected[row].v_scale, kQuantGroups, geometry_,
                                   logical_capacity_, table, expected_vs);
            }
            failures +=
                verify_exact((label + " cache-k-code").c_str(),
                             copy_from_guarded<std::int8_t>(k_, k_code_elements_), expected_k);
            failures += verify_exact((label + " cache-k-scale").c_str(),
                                     copy_from_guarded<std::uint16_t>(k_scale_, k_scale_elements_),
                                     expected_ks);
            failures +=
                verify_exact((label + " cache-v-code").c_str(),
                             copy_from_guarded<std::int8_t>(v_, v_code_elements_), expected_v);
            failures += verify_exact((label + " cache-v-scale").c_str(),
                                     copy_from_guarded<std::uint16_t>(v_scale_, v_scale_elements_),
                                     expected_vs);
        } else if (storage_ == KvCacheStorage::Fp8E4M3Row256) {
            std::vector<std::uint8_t> expected_k(k_code_elements_, 0);
            std::vector<std::uint8_t> expected_v(v_code_elements_, 0);
            std::vector<std::uint16_t> expected_ks(k_scale_elements_, 0);
            std::vector<std::uint16_t> expected_vs(v_scale_elements_, 0);
            for (std::size_t row = 0; row < rows_; ++row) {
                const std::span<const std::int32_t> table = row_table(row);
                scatter_paged_into(expected[row].k_fp8, kHeadDim, geometry_, logical_capacity_,
                                   table, expected_k);
                scatter_paged_into(expected[row].v_fp8, kHeadDim, geometry_, logical_capacity_,
                                   table, expected_v);
                scatter_paged_into(expected[row].k_scale, kFp8QuantGroups, geometry_,
                                   logical_capacity_, table, expected_ks);
                scatter_paged_into(expected[row].v_scale, kFp8QuantGroups, geometry_,
                                   logical_capacity_, table, expected_vs);
            }
            failures +=
                verify_exact((label + " cache-k-code").c_str(),
                             copy_from_guarded<std::uint8_t>(k_, k_code_elements_), expected_k);
            failures +=
                verify_exact((label + " cache-v-code").c_str(),
                             copy_from_guarded<std::uint8_t>(v_, v_code_elements_), expected_v);
            failures += verify_exact((label + " cache-k-scale").c_str(),
                                     copy_from_guarded<std::uint16_t>(k_scale_, k_scale_elements_),
                                     expected_ks);
            failures += verify_exact((label + " cache-v-scale").c_str(),
                                     copy_from_guarded<std::uint16_t>(v_scale_, v_scale_elements_),
                                     expected_vs);
        } else if (storage_ == KvCacheStorage::Fp8KeyNvfp4Value) {
            std::vector<std::uint8_t> expected_k(k_code_elements_, 0);
            std::vector<std::uint8_t> expected_v(v_code_elements_, 0);
            std::vector<std::uint16_t> expected_ks(k_scale_elements_, 0);
            std::vector<std::uint8_t> expected_vs(v_scale_elements_, 0);
            for (std::size_t row = 0; row < rows_; ++row) {
                const std::span<const std::int32_t> table = row_table(row);
                scatter_paged_into(expected[row].k_fp8, kHeadDim, geometry_, logical_capacity_,
                                   table, expected_k);
                scatter_paged_into(expected[row].v_nvfp4, kNvfp4CodeBytes, geometry_,
                                   logical_capacity_, table, expected_v);
                scatter_paged_into(expected[row].k_scale, kFp8QuantGroups, geometry_,
                                   logical_capacity_, table, expected_ks);
                scatter_paged_into(expected[row].v_nvfp4_scale, kNvfp4QuantGroups, geometry_,
                                   logical_capacity_, table, expected_vs);
            }
            failures +=
                verify_exact((label + " cache-k-code").c_str(),
                             copy_from_guarded<std::uint8_t>(k_, k_code_elements_), expected_k);
            failures +=
                verify_exact((label + " cache-v-code").c_str(),
                             copy_from_guarded<std::uint8_t>(v_, v_code_elements_), expected_v);
            failures += verify_exact((label + " cache-k-scale").c_str(),
                                     copy_from_guarded<std::uint16_t>(k_scale_, k_scale_elements_),
                                     expected_ks);
            failures += verify_exact((label + " cache-v-scale").c_str(),
                                     copy_from_guarded<std::uint8_t>(v_scale_, v_scale_elements_),
                                     expected_vs);
        } else {
            std::vector<std::uint8_t> expected_k(k_code_elements_, 0);
            std::vector<std::uint8_t> expected_v(v_code_elements_, 0);
            std::vector<std::uint8_t> expected_ks(k_scale_elements_, 0);
            std::vector<std::uint8_t> expected_vs(v_scale_elements_, 0);
            for (std::size_t row = 0; row < rows_; ++row) {
                const std::span<const std::int32_t> table = row_table(row);
                scatter_paged_into(expected[row].k_nvfp4, kNvfp4CodeBytes, geometry_,
                                   logical_capacity_, table, expected_k);
                scatter_paged_into(expected[row].v_nvfp4, kNvfp4CodeBytes, geometry_,
                                   logical_capacity_, table, expected_v);
                scatter_paged_into(expected[row].k_nvfp4_scale, kNvfp4QuantGroups, geometry_,
                                   logical_capacity_, table, expected_ks);
                scatter_paged_into(expected[row].v_nvfp4_scale, kNvfp4QuantGroups, geometry_,
                                   logical_capacity_, table, expected_vs);
            }
            failures +=
                verify_exact((label + " cache-k-code").c_str(),
                             copy_from_guarded<std::uint8_t>(k_, k_code_elements_), expected_k);
            failures +=
                verify_exact((label + " cache-v-code").c_str(),
                             copy_from_guarded<std::uint8_t>(v_, v_code_elements_), expected_v);
            failures += verify_exact((label + " cache-k-scale").c_str(),
                                     copy_from_guarded<std::uint8_t>(k_scale_, k_scale_elements_),
                                     expected_ks);
            failures += verify_exact((label + " cache-v-scale").c_str(),
                                     copy_from_guarded<std::uint8_t>(v_scale_, v_scale_elements_),
                                     expected_vs);
        }
        failures +=
            verify_exact((label + " block tables unchanged").c_str(),
                         copy_from_guarded<std::int32_t>(block_tables_, block_tables_host_.size()),
                         block_tables_host_);
        failures += k_.verify_guards((label + " cache-k guard").c_str());
        failures += v_.verify_guards((label + " cache-v guard").c_str());
        if (layout_.key.scale_extent != 0) {
            failures += k_scale_.verify_guards((label + " cache-k-scale guard").c_str());
        }
        if (layout_.value.scale_extent != 0) {
            failures += v_scale_.verify_guards((label + " cache-v-scale guard").c_str());
        }
        failures += block_tables_.verify_guards((label + " block tables guard").c_str());
        return failures;
    }

private:
    [[nodiscard]] std::span<const std::int32_t> row_table(std::size_t row) const {
        return std::span<const std::int32_t>(block_tables_host_.data() +
                                                 row * static_cast<std::size_t>(logical_pages_),
                                             static_cast<std::size_t>(logical_pages_));
    }

    void scatter_bf16_rows(std::span<const HostCache> rows, std::vector<std::uint16_t>& k,
                           std::vector<std::uint16_t>& v) const {
        for (std::size_t row = 0; row < rows_; ++row) {
            const std::span<const std::int32_t> table = row_table(row);
            scatter_paged_into(rows[row].k_bf16, kHeadDim, geometry_, logical_capacity_, table, k);
            scatter_paged_into(rows[row].v_fp16, kHeadDim, geometry_, logical_capacity_, table, v);
        }
    }

    void upload_rows(std::span<const HostCache> rows) {
        if (storage_ == KvCacheStorage::BFloat16) {
            std::vector<std::uint16_t> physical_k(k_code_elements_, 0);
            std::vector<std::uint16_t> physical_v(v_code_elements_, 0);
            scatter_bf16_rows(rows, physical_k, physical_v);
            k_.copy_from_host(physical_k.data(), physical_k.size() * sizeof(std::uint16_t));
            v_.copy_from_host(physical_v.data(), physical_v.size() * sizeof(std::uint16_t));
            return;
        }
        if (storage_ == KvCacheStorage::Int8Group64) {
            std::vector<std::int8_t> physical_k(k_code_elements_, 0);
            std::vector<std::int8_t> physical_v(v_code_elements_, 0);
            std::vector<std::uint16_t> physical_ks(k_scale_elements_, 0);
            std::vector<std::uint16_t> physical_vs(v_scale_elements_, 0);
            for (std::size_t row = 0; row < rows_; ++row) {
                const std::span<const std::int32_t> table = row_table(row);
                scatter_paged_into(rows[row].k_i8, kHeadDim, geometry_, logical_capacity_, table,
                                   physical_k);
                scatter_paged_into(rows[row].v_i8, kHeadDim, geometry_, logical_capacity_, table,
                                   physical_v);
                scatter_paged_into(rows[row].k_scale, kQuantGroups, geometry_, logical_capacity_,
                                   table, physical_ks);
                scatter_paged_into(rows[row].v_scale, kQuantGroups, geometry_, logical_capacity_,
                                   table, physical_vs);
            }
            k_.copy_from_host(physical_k.data(), physical_k.size() * sizeof(std::int8_t));
            v_.copy_from_host(physical_v.data(), physical_v.size() * sizeof(std::int8_t));
            k_scale_.copy_from_host(physical_ks.data(), physical_ks.size() * sizeof(std::uint16_t));
            v_scale_.copy_from_host(physical_vs.data(), physical_vs.size() * sizeof(std::uint16_t));
            return;
        }
        if (storage_ == KvCacheStorage::Fp8E4M3Row256) {
            std::vector<std::uint8_t> physical_k(k_code_elements_, 0);
            std::vector<std::uint8_t> physical_v(v_code_elements_, 0);
            std::vector<std::uint16_t> physical_ks(k_scale_elements_, 0);
            std::vector<std::uint16_t> physical_vs(v_scale_elements_, 0);
            for (std::size_t row = 0; row < rows_; ++row) {
                const std::span<const std::int32_t> table = row_table(row);
                scatter_paged_into(rows[row].k_fp8, kHeadDim, geometry_, logical_capacity_, table,
                                   physical_k);
                scatter_paged_into(rows[row].v_fp8, kHeadDim, geometry_, logical_capacity_, table,
                                   physical_v);
                scatter_paged_into(rows[row].k_scale, kFp8QuantGroups, geometry_, logical_capacity_,
                                   table, physical_ks);
                scatter_paged_into(rows[row].v_scale, kFp8QuantGroups, geometry_, logical_capacity_,
                                   table, physical_vs);
            }
            k_.copy_from_host(physical_k.data(), physical_k.size());
            v_.copy_from_host(physical_v.data(), physical_v.size());
            k_scale_.copy_from_host(physical_ks.data(), physical_ks.size() * sizeof(std::uint16_t));
            v_scale_.copy_from_host(physical_vs.data(), physical_vs.size() * sizeof(std::uint16_t));
            return;
        }
        if (storage_ == KvCacheStorage::Fp8KeyNvfp4Value) {
            std::vector<std::uint8_t> physical_k(k_code_elements_, 0);
            std::vector<std::uint8_t> physical_v(v_code_elements_, 0);
            std::vector<std::uint16_t> physical_ks(k_scale_elements_, 0);
            std::vector<std::uint8_t> physical_vs(v_scale_elements_, 0);
            for (std::size_t row = 0; row < rows_; ++row) {
                const std::span<const std::int32_t> table = row_table(row);
                scatter_paged_into(rows[row].k_fp8, kHeadDim, geometry_, logical_capacity_, table,
                                   physical_k);
                scatter_paged_into(rows[row].v_nvfp4, kNvfp4CodeBytes, geometry_, logical_capacity_,
                                   table, physical_v);
                scatter_paged_into(rows[row].k_scale, kFp8QuantGroups, geometry_, logical_capacity_,
                                   table, physical_ks);
                scatter_paged_into(rows[row].v_nvfp4_scale, kNvfp4QuantGroups, geometry_,
                                   logical_capacity_, table, physical_vs);
            }
            k_.copy_from_host(physical_k.data(), physical_k.size());
            v_.copy_from_host(physical_v.data(), physical_v.size());
            k_scale_.copy_from_host(physical_ks.data(), physical_ks.size() * sizeof(std::uint16_t));
            v_scale_.copy_from_host(physical_vs.data(), physical_vs.size());
            return;
        }
        std::vector<std::uint8_t> physical_k(k_code_elements_, 0);
        std::vector<std::uint8_t> physical_v(v_code_elements_, 0);
        std::vector<std::uint8_t> physical_ks(k_scale_elements_, 0);
        std::vector<std::uint8_t> physical_vs(v_scale_elements_, 0);
        for (std::size_t row = 0; row < rows_; ++row) {
            const std::span<const std::int32_t> table = row_table(row);
            scatter_paged_into(rows[row].k_nvfp4, kNvfp4CodeBytes, geometry_, logical_capacity_,
                               table, physical_k);
            scatter_paged_into(rows[row].v_nvfp4, kNvfp4CodeBytes, geometry_, logical_capacity_,
                               table, physical_v);
            scatter_paged_into(rows[row].k_nvfp4_scale, kNvfp4QuantGroups, geometry_,
                               logical_capacity_, table, physical_ks);
            scatter_paged_into(rows[row].v_nvfp4_scale, kNvfp4QuantGroups, geometry_,
                               logical_capacity_, table, physical_vs);
        }
        k_.copy_from_host(physical_k.data(), physical_k.size());
        v_.copy_from_host(physical_v.data(), physical_v.size());
        k_scale_.copy_from_host(physical_ks.data(), physical_ks.size());
        v_scale_.copy_from_host(physical_vs.data(), physical_vs.size());
    }

    Geometry geometry_;
    KvCacheStorage storage_;
    TestCacheLayout layout_;
    std::size_t rows_;
    std::int32_t logical_capacity_;
    std::int32_t logical_pages_;
    std::int32_t physical_pages_;
    std::vector<std::int32_t> block_tables_host_;
    std::size_t k_code_elements_;
    std::size_t v_code_elements_;
    std::size_t k_scale_elements_;
    std::size_t v_scale_elements_;
    GuardedDeviceBuffer k_;
    GuardedDeviceBuffer v_;
    GuardedDeviceBuffer k_scale_;
    GuardedDeviceBuffer v_scale_;
    GuardedDeviceBuffer block_tables_;
};

int verify_cache(const std::string& label, const HostCache& got, const HostCache& expected) {
    int failures = 0;
    if (expected.storage == KvCacheStorage::BFloat16) {
        failures += verify_exact((label + " cache-k").c_str(), got.k_bf16, expected.k_bf16);
        failures += verify_exact((label + " cache-v").c_str(), got.v_fp16, expected.v_fp16);
    } else if (expected.storage == KvCacheStorage::Int8Group64) {
        failures += verify_exact((label + " cache-k-code").c_str(), got.k_i8, expected.k_i8);
        failures += verify_exact((label + " cache-k-scale").c_str(), got.k_scale, expected.k_scale);


        failures += verify_exact((label + " cache-v-code").c_str(), got.v_i8, expected.v_i8);
        failures += verify_exact((label + " cache-v-scale").c_str(), got.v_scale, expected.v_scale);
    } else if (expected.storage == KvCacheStorage::Fp8E4M3Row256) {
        failures += verify_exact((label + " cache-k-code").c_str(), got.k_fp8, expected.k_fp8);
        failures += verify_exact((label + " cache-k-scale").c_str(), got.k_scale, expected.k_scale);


        failures += verify_exact((label + " cache-v-code").c_str(), got.v_fp8, expected.v_fp8);
        failures += verify_exact((label + " cache-v-scale").c_str(), got.v_scale, expected.v_scale);
    } else if (expected.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        failures += verify_exact((label + " cache-k-code").c_str(), got.k_fp8, expected.k_fp8);
        failures += verify_exact((label + " cache-k-scale").c_str(), got.k_scale, expected.k_scale);


        failures += verify_exact((label + " cache-v-code").c_str(), got.v_nvfp4, expected.v_nvfp4);
        failures += verify_exact((label + " cache-v-scale").c_str(), got.v_nvfp4_scale,
                                 expected.v_nvfp4_scale);
    } else {
        failures += verify_exact((label + " cache-k-code").c_str(), got.k_nvfp4, expected.k_nvfp4);
        failures += verify_exact((label + " cache-k-scale").c_str(), got.k_nvfp4_scale,
                                 expected.k_nvfp4_scale);


        failures += verify_exact((label + " cache-v-code").c_str(), got.v_nvfp4, expected.v_nvfp4);
        failures += verify_exact((label + " cache-v-scale").c_str(), got.v_nvfp4_scale,
                                 expected.v_nvfp4_scale);
    }
    return failures;
}

int verify_input(const std::string& label, const GuardedDeviceBuffer& device,
                 const std::vector<std::uint16_t>& expected) {
    int failures = verify_exact(
        label.c_str(), copy_from_guarded<std::uint16_t>(device, expected.size()), expected);
    failures += device.verify_guards((label + " guard").c_str());
    return failures;
}

int verify_positions(const std::string& label, const GuardedDeviceBuffer& device,
                     const std::vector<std::int32_t>& expected) {
    int failures = verify_exact(label.c_str(),
                                copy_from_guarded<std::int32_t>(device, expected.size()), expected);
    failures += device.verify_guards((label + " guard").c_str());
    return failures;
}

const char* cache_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return "bf16";
    case KvCacheStorage::Int8Group64:
        return "int8-g64";
    case KvCacheStorage::Fp8E4M3Row256:
        return "fp8-e4m3fn-row256";
    case KvCacheStorage::Nvfp4Group16:
        return "nvfp4-g16";
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return "k8v4";
    }
    return "unknown";
}

// `tokens`: of a one-row call, which may take the prompt kernel.
ReductionCriterion attention_criterion(KvCacheStorage storage, int tokens = 0) {
    if (storage == KvCacheStorage::BFloat16 && tokens > 0 &&
        ops::detail::causal_prompt_takes(storage, 1, tokens,
                                         ops::detail::bf16_kv_grouped_max_width(1)))
        return kAttentionBf16PromptCriterion;
    if (storage == KvCacheStorage::BFloat16) return kAttentionBf16Criterion;
    if (storage == KvCacheStorage::Int8Group64) return kAttentionInt8Criterion;
    if (storage == KvCacheStorage::Fp8E4M3Row256) return kAttentionFp8Criterion;
    if (storage == KvCacheStorage::Nvfp4Group16) return kAttentionNvfp4Criterion;
    if (storage == KvCacheStorage::Fp8KeyNvfp4Value) return kAttentionK8V4Criterion;
    throw std::logic_error("unregistered causal-attention test storage");
}

// The gated route rounds to BF16 twice -- once on the attention result, once on the product with
// the gate -- where the ungated route rounds once. The second rounding moves an element by at
// most 2^-9 of itself, and the gate cannot enlarge an element, so 2^-9 is what both the
// relative-L2 bound and the bound taken relative to the largest reference have to grow by. The
// absolute floor is unchanged: it is there for elements near zero, which the extra rounding
// cannot move by more than it already covers.
ReductionCriterion gated_attention_criterion(KvCacheStorage storage) {
    ReductionCriterion criterion = attention_criterion(storage);
    criterion.relative_l2 += 0x1p-9;
    criterion.gross_relative_to_max_reference += 0x1p-9;
    return criterion;
}

int verify_attention(const std::string& label, const std::vector<double>& actual,
                     const std::vector<double>& reference, const ReductionCriterion& criterion) {
    return verify_reduction(label.c_str(), actual, reference, criterion);
}

std::string case_label(const char* entry, const Geometry& geometry, KvCacheStorage storage,
                       const AttentionCase& test_case, MappingPattern mapping) {
    return std::string(entry) + " " + geometry.name + " " + cache_name(storage) +
           " mapping=" + mapping_name(mapping) + " T=" + std::to_string(test_case.tokens) +
           " keys=" + std::to_string(test_case.base + test_case.tokens) +
           " envelope_max=" + std::to_string(test_case.envelope_max) +
           " qk_amplitude=" + std::to_string(test_case.qk_amplitude) +
           (test_case.graph_replay ? " graph-replay" : "");
}

template <class Launch>
void launch_attention_case(Launch&& launch, bool graph_replay) {
    if (!graph_replay) {
        launch(nullptr);
        cuda_synchronize();
        return;
    }

    // Prime route-local CUDA function attributes before stream capture. The append route writes
    // the same represented values to the same positions, so this does not change its oracle.
    launch(nullptr);
    cuda_synchronize();

    cudaStream_t stream        = nullptr;
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "create causal-attention graph stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
               "begin causal-attention capture");
    launch(stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end causal-attention capture");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "instantiate causal-attention graph");
    for (int replay = 0; replay < 2; ++replay) {
        cuda_check(cudaGraphLaunch(executable, stream), "launch causal-attention graph");
    }
    cuda_check(cudaStreamSynchronize(stream), "synchronize causal-attention graph");
    cuda_check(cudaGraphExecDestroy(executable), "destroy causal-attention graph executable");
    cuda_check(cudaGraphDestroy(graph), "destroy causal-attention graph");
    cuda_check(cudaStreamDestroy(stream), "destroy causal-attention graph stream");
}

void inject_codec_edges(const Geometry& geometry, std::int32_t tokens, std::vector<float>& k,
                        std::vector<float>& v) {
    if (tokens == 0) return;
    for (std::int32_t d = 0; d < kQuantGroup; ++d) {
        k[kv_input_index(geometry, 0, d, 0)]               = 0.0f;
        v[kv_input_index(geometry, 0, kQuantGroup + d, 0)] = 0.0f;
    }
    k[kv_input_index(geometry, geometry.kv_heads - 1, 0, tokens - 1)] = -1.0f;
    v[kv_input_index(geometry, geometry.kv_heads - 1, 0, tokens - 1)] = 1.0f;
}

// Qualify large production widths against selected independent oracle rows;
// execution, cache-state checks and guards still cover the entire request.
template <class T>
std::vector<T> select_query_columns(const std::vector<T>& values, std::size_t stride,
                                    std::span<const int> queries) {
    if (queries.empty()) return values;
    std::vector<T> result(stride * queries.size());
    for (std::size_t i = 0; i < queries.size(); ++i)
        std::copy_n(values.begin() + queries[i] * stride, stride, result.begin() + i * stride);
    return result;
}

// On Volta a prefill wider than the grouped tiles takes split-D flash attention when its run is
// exact, so the capacity query of an INT8 envelope covers the widest exact run it admits
// (int8_volta_splitd_takes); a run of an inexact envelope keeps the tiled kernel and peaks below.
bool volta_splitd_reserved(const Geometry& geometry, KvCacheStorage storage, std::int32_t tokens,
                           ops::CausalAttentionExecutionEnvelope envelope) {
    if (storage != KvCacheStorage::Int8Group64 ||
        envelope.min_visible_keys == envelope.max_visible_keys) {
        return false;
    }
    return ops::detail::int8_volta_splitd_takes(
        geometry.q_heads, geometry.kv_heads, tokens, 1,
        {envelope.max_visible_keys, envelope.max_visible_keys});
}

int run_a1_case(DeviceExecutionView execution, const Geometry& geometry, KvCacheStorage storage,
                const AttentionCase& test_case, MappingPattern mapping,
                std::span<const int> oracle_queries         = {},
                std::span<const std::uint32_t> graph_limits = {}) {
    const std::int32_t total       = test_case.base + test_case.tokens;
    const std::int32_t max_context = static_cast<std::int32_t>(
        std::max<std::uint32_t>(static_cast<std::uint32_t>(total + 3), test_case.envelope_max));
    const std::size_t q_elements = static_cast<std::size_t>(kHeadDim) *
                                   static_cast<std::size_t>(geometry.q_heads) *
                                   static_cast<std::size_t>(test_case.tokens);
    const std::size_t kv_elements = static_cast<std::size_t>(kHeadDim) *
                                    static_cast<std::size_t>(geometry.kv_heads) *
                                    static_cast<std::size_t>(test_case.tokens);
    const float amplitude = test_case.qk_amplitude;
    std::vector<float> q  = make_bf16_values(q_elements, test_case.seed, -amplitude, amplitude);
    if (test_case.zero_q) std::fill(q.begin(), q.end(), 0.0f);
    std::vector<float> k =
        make_bf16_values(kv_elements, test_case.seed + 1u, -amplitude, amplitude);
    std::vector<float> v = make_bf16_values(kv_elements, test_case.seed + 2u, -1.0f, 1.0f);
    inject_codec_edges(geometry, test_case.tokens, k, v);
    std::vector<std::int32_t> positions(static_cast<std::size_t>(test_case.tokens));
    for (std::int32_t token = 0; token < test_case.tokens; ++token) {
        positions[static_cast<std::size_t>(token)] = test_case.base + token;
    }
    ops::CausalAttentionExecutionEnvelope envelope{static_cast<std::uint32_t>(total),
                                                   test_case.envelope_max};

    const HostCache initial =
        make_cache(geometry, storage, total + 3, test_case.seed + 10u, amplitude);
    HostCache expected = initial;
    append_cache(expected, k, v, positions);
    const std::vector<double> reference =
        ideal_attention(select_query_columns(q, kHeadDim * geometry.q_heads, oracle_queries),
                        expected, select_query_columns(positions, 1, oracle_queries));
    DeviceCache cache(initial, mapping, max_context);

    const std::vector<std::uint16_t> q_bits = to_bf16_bits(q);
    const std::vector<std::uint16_t> k_bits = to_bf16_bits(k);
    const std::vector<std::uint16_t> v_bits = to_bf16_bits(v);
    GuardedDeviceBuffer dq(q_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dk(k_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dv(v_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dp(positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer dtable_row(sizeof(std::int32_t));
    GuardedDeviceBuffer dout(q_bits.size() * sizeof(std::uint16_t));
    dq.copy_from_host(q_bits.data(), q_bits.size() * sizeof(std::uint16_t));
    dk.copy_from_host(k_bits.data(), k_bits.size() * sizeof(std::uint16_t));
    dv.copy_from_host(v_bits.data(), v_bits.size() * sizeof(std::uint16_t));
    dp.copy_from_host(positions.data(), positions.size() * sizeof(std::int32_t));
    const std::int32_t table_row = 0;
    dtable_row.copy_from_host(&table_row, sizeof(table_row));
    std::vector<std::uint16_t> output_canary(q_bits.size(), kOutputCanary);
    dout.copy_from_host(output_canary.data(), output_canary.size() * sizeof(std::uint16_t));

    Tensor tq(dq.data(), DType::BF16, {kHeadDim, geometry.q_heads, test_case.tokens});
    Tensor tk(dk.data(), DType::BF16, {kHeadDim, geometry.kv_heads, test_case.tokens});
    Tensor tv(dv.data(), DType::BF16, {kHeadDim, geometry.kv_heads, test_case.tokens});
    Tensor tp(dp.data(), DType::I32, {test_case.tokens});
    Tensor ttable_row(dtable_row.data(), DType::I32, {1});
    Tensor tout(dout.data(), DType::BF16, {kHeadDim, geometry.q_heads, test_case.tokens});
    const std::size_t workspace_bytes = ops::causal_softmax_attention_workspace_capacity_bytes(
        op_geometry(geometry), storage, envelope, 1, test_case.tokens, test_case.tokens, execution);
    GuardedDeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{workspace_buffer.data(), workspace_buffer.bytes()});

    int graph_failures = 0;
    const auto launch  = [&](cudaStream_t stream) {
        ops::causal_softmax_attention(tq, tk, tv, tp, Tensor{}, ttable_row, op_geometry(geometry),
                                       kAttentionScale, cache.batch_view(), envelope, workspace,
                                       tout, execution.on_stream(stream));
    };
    if (graph_limits.empty()) {
        launch_attention_case(launch, test_case.graph_replay);
    } else {
        DecodeGraphExecutable executable;
        for (const auto limit : graph_limits) {
            envelope.max_visible_keys = limit;
            launch(execution.stream);
            cuda_synchronize();
            DecodeGraphDefinition definition;
            definition.capture(execution.stream, [&] { launch(execution.stream); });
            if (executable.ready())
                executable.update(definition);
            else
                executable.instantiate(definition);
            dout.copy_from_host(output_canary.data(), output_canary.size() * sizeof(std::uint16_t));
            cuda_synchronize();
            executable.launch(execution.stream);
            cuda_synchronize();
            const auto actual = copy_from_guarded<std::uint16_t>(dout, q_bits.size());
            graph_failures +=
                verify_attention(std::string(cache_name(storage)) + " attention envelope update",
                                 bf16_bits_to_double(select_query_columns(
                                     actual, kHeadDim * geometry.q_heads, oracle_queries)),
                                 reference, attention_criterion(storage));
        }
    }

    const std::string label =
        case_label("causal_softmax_attention", geometry, storage, test_case, mapping);
    const std::vector<std::uint16_t> output_bits =
        copy_from_guarded<std::uint16_t>(dout, q_bits.size());
    int failures = graph_failures +
                   verify_attention(label,
                                    bf16_bits_to_double(select_query_columns(
                                        output_bits, kHeadDim * geometry.q_heads, oracle_queries)),
                                    reference, attention_criterion(storage, test_case.tokens));
    failures += verify_cache(label, cache.snapshot(), expected);
    if (storage == KvCacheStorage::Nvfp4Group16 || storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        DeviceCache standalone(initial, mapping, max_context);
        ops::kv_cache_append(tk, tv, tp, standalone.view(), nullptr);
        cuda_synchronize();
        failures += verify_cache(label + " fused/standalone byte parity", cache.snapshot(),
                                 standalone.snapshot());
        failures += standalone.verify_guards(label + " standalone append");
    }
    failures += verify_input(label + " q unchanged", dq, q_bits);
    failures += verify_input(label + " k unchanged", dk, k_bits);
    failures += verify_input(label + " v unchanged", dv, v_bits);
    failures += verify_positions(label + " positions unchanged", dp, positions);
    failures += verify_positions(label + " table row unchanged", dtable_row, {table_row});
    failures += dout.verify_guards((label + " output").c_str());
    failures += workspace_buffer.verify_guards((label + " workspace").c_str());
    if (workspace.used() != 0 ||
        !workspace_query_holds(workspace.peak_used(), workspace_bytes,
                               volta_splitd_reserved(geometry, storage, test_case.tokens, envelope))) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    failures += cache.verify_guards(label);
    return failures;
}

int run_a3_case(DeviceExecutionView execution, const Geometry& geometry, KvCacheStorage storage,
                const AttentionCase& test_case, MappingPattern mapping,
                std::span<const int> oracle_queries = {}) {
    const std::int32_t total       = test_case.base + test_case.tokens;
    const std::int32_t max_context = static_cast<std::int32_t>(
        std::max<std::uint32_t>(static_cast<std::uint32_t>(total + 3), test_case.envelope_max));
    const std::size_t q_elements = static_cast<std::size_t>(kHeadDim) *
                                   static_cast<std::size_t>(geometry.q_heads) *
                                   static_cast<std::size_t>(test_case.tokens);
    const float amplitude = test_case.qk_amplitude;
    std::vector<float> q  = make_bf16_values(q_elements, test_case.seed, -amplitude, amplitude);
    if (test_case.zero_q) std::fill(q.begin(), q.end(), 0.0f);
    std::vector<std::int32_t> positions(static_cast<std::size_t>(test_case.tokens));
    for (std::int32_t token = 0; token < test_case.tokens; ++token) {
        positions[static_cast<std::size_t>(token)] = test_case.base + token;
    }
    const ops::CausalAttentionExecutionEnvelope envelope{static_cast<std::uint32_t>(total),
                                                         test_case.envelope_max};

    const HostCache cache_host =
        make_cache(geometry, storage, total + 3, test_case.seed + 10u, amplitude);
    const std::vector<double> reference =
        ideal_attention(select_query_columns(q, kHeadDim * geometry.q_heads, oracle_queries),
                        cache_host, select_query_columns(positions, 1, oracle_queries));
    DeviceCache cache(cache_host, mapping, max_context);

    const std::vector<std::uint16_t> q_bits = to_bf16_bits(q);
    GuardedDeviceBuffer dq(q_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dp(positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer dout(q_bits.size() * sizeof(std::uint16_t));
    dq.copy_from_host(q_bits.data(), q_bits.size() * sizeof(std::uint16_t));
    dp.copy_from_host(positions.data(), positions.size() * sizeof(std::int32_t));
    std::vector<std::uint16_t> output_canary(q_bits.size(), kOutputCanary);
    dout.copy_from_host(output_canary.data(), output_canary.size() * sizeof(std::uint16_t));

    Tensor tq(dq.data(), DType::BF16, {kHeadDim, geometry.q_heads, test_case.tokens});
    Tensor tp(dp.data(), DType::I32, {test_case.tokens});
    Tensor tout(dout.data(), DType::BF16, {kHeadDim, geometry.q_heads, test_case.tokens});
    const std::size_t workspace_bytes = ops::causal_softmax_attention_workspace_capacity_bytes(
        op_geometry(geometry), storage, envelope, 1, test_case.tokens, test_case.tokens, execution);
    GuardedDeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{workspace_buffer.data(), workspace_buffer.bytes()});

    launch_attention_case(
        [&](cudaStream_t stream) {
            ops::causal_softmax_attention_cached(tq, tp, op_geometry(geometry), kAttentionScale,
                                                 cache.view(), envelope, workspace, tout,
                                                 execution.on_stream(stream));
        },
        test_case.graph_replay);

    const std::string label =
        case_label("causal_softmax_attention_cached", geometry, storage, test_case, mapping);
    const std::vector<std::uint16_t> output_bits =
        copy_from_guarded<std::uint16_t>(dout, q_bits.size());
    int failures = verify_attention(label,
                                    bf16_bits_to_double(select_query_columns(
                                        output_bits, kHeadDim * geometry.q_heads, oracle_queries)),
                                    reference, attention_criterion(storage, test_case.tokens));
    failures += verify_cache(label + " cache unchanged", cache.snapshot(), cache_host);
    failures += verify_input(label + " q unchanged", dq, q_bits);
    failures += verify_positions(label + " positions unchanged", dp, positions);
    failures += dout.verify_guards((label + " output").c_str());
    failures += workspace_buffer.verify_guards((label + " workspace").c_str());
    if (workspace.used() != 0 ||
        !workspace_query_holds(workspace.peak_used(), workspace_bytes,
                               volta_splitd_reserved(geometry, storage, test_case.tokens, envelope))) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    failures += cache.verify_guards(label);
    return failures;
}

struct BatchAttentionCase {
    std::int32_t width;
    std::vector<std::int32_t> contexts;
    std::vector<std::int32_t> valid_columns;
    std::vector<std::int32_t> table_rows;
    MappingPattern mapping;
    std::uint32_t seed;
    bool graph_replay = false;
    // Optional per-replay contexts exercise large live-length changes with stable device views.
    std::vector<std::vector<std::int32_t>> replay_contexts;
    // Of a row's valid columns the last so many stand beside its chain (`places`); empty: no such
    // rows, and the op gets no places.
    std::vector<std::int32_t> sides;
};

std::vector<float> extract_request_columns(const std::vector<float>& source,
                                           std::size_t column_elements, std::int32_t width,
                                           std::int32_t request, std::int32_t valid) {
    const std::size_t begin = static_cast<std::size_t>(request) * width * column_elements;
    std::vector<float> result(static_cast<std::size_t>(valid) * column_elements);
    std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(begin), result.size(), result.begin());
    return result;
}

void insert_request_columns(const std::vector<double>& source, std::size_t column_elements,
                            std::int32_t width, std::int32_t request,
                            std::vector<double>& destination) {
    const std::size_t begin = static_cast<std::size_t>(request) * width * column_elements;
    std::copy(source.begin(), source.end(),
              destination.begin() + static_cast<std::ptrdiff_t>(begin));
}

int verify_invalid_columns_zero(const std::string& label, std::span<const std::uint16_t> output,
                                const Geometry& geometry, std::int32_t width,
                                std::span<const std::int32_t> valid_columns) {
    int failures                      = 0;
    const std::size_t column_elements = static_cast<std::size_t>(kHeadDim) * geometry.q_heads;
    for (std::size_t batch = 0; batch < valid_columns.size(); ++batch) {
        for (std::int32_t token = valid_columns[batch]; token < width; ++token) {
            const std::size_t begin =
                (batch * static_cast<std::size_t>(width) + token) * column_elements;
            for (std::size_t element = 0; element < column_elements; ++element) {
                if (output[begin + element] != 0) {
                    if (failures == 0) {
                        std::cerr << label << ": invalid output column is not BF16 zero at row "
                                  << batch << " column " << token << '\n';
                    }
                    ++failures;
                }
            }
        }
    }
    return failures;
}

int run_batch_case(DeviceExecutionView execution, const Geometry& geometry, KvCacheStorage storage,
                   const BatchAttentionCase& test_case, int envelope_max = 0,
                   std::span<const std::uint32_t> graph_limits = {}) {
    const int batch = test_case.contexts.size(), width = test_case.width;
    const int pool_rows = std::max(
        batch, *std::max_element(test_case.table_rows.begin(), test_case.table_rows.end()) + 1);
    int maximum_visible = 1;
    for (int b = 0; b < batch; ++b)
        maximum_visible = std::max(
            maximum_visible,
            test_case.contexts[b] + (test_case.graph_replay ? width : test_case.valid_columns[b]));
    for (const auto& contexts : test_case.replay_contexts)
        for (const int context : contexts)
            maximum_visible = std::max(maximum_visible, context + width);
    for (const auto limit : graph_limits)
        envelope_max = std::max(envelope_max, static_cast<int>(limit));
    ops::CausalAttentionExecutionEnvelope envelope{
        test_case.graph_replay ? 1U : static_cast<unsigned>(maximum_visible),
        static_cast<unsigned>(std::max(maximum_visible, envelope_max))};
    const std::size_t q_column_elements  = std::size_t(kHeadDim) * geometry.q_heads,
                      kv_column_elements = std::size_t(kHeadDim) * geometry.kv_heads;
    const std::size_t columns            = std::size_t(width) * batch;
    auto q = make_bf16_values(q_column_elements * columns, test_case.seed, -.25f, .25f);
    auto k = make_bf16_values(kv_column_elements * columns, test_case.seed + 1u, -.25f, .25f);
    auto v = make_bf16_values(kv_column_elements * columns, test_case.seed + 2u, -1.f, 1.f);
    inject_codec_edges(geometry, columns, k, v);
    std::vector<HostCache> initial;
    // Cover every replay's live prefix plus a writable-tail guard; future table capacity does
    // not require generating, encoding or copying nonexistent KV rows.
    for (int row = 0; row < pool_rows; ++row)
        initial.push_back(
            make_cache(geometry, storage, maximum_visible + 3, test_case.seed + 20u + 3u * row));
    auto expected = initial;
    BatchDeviceCache cache(initial, test_case.mapping, envelope.max_visible_keys);
    std::optional<BatchDeviceCache> control;
    if (test_case.graph_replay)
        control.emplace(initial, test_case.mapping, envelope.max_visible_keys);
    GuardedDeviceBuffer dq(q.size() * 2), dk(k.size() * 2), dv(v.size() * 2), dp(columns * 4),
        dvalid(batch * 4), dlanes(batch * 4), dout(q.size() * 2), dplaces(columns * 4);
    Tensor tq(dq.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, batch});
    Tensor tk(dk.data(), DType::BF16, {kHeadDim, geometry.kv_heads, width, batch}),
        tv(dv.data(), DType::BF16, {kHeadDim, geometry.kv_heads, width, batch});
    Tensor tp(dp.data(), DType::I32, {width, batch}), tvalid(dvalid.data(), DType::I32, {batch}),
        tlanes(dlanes.data(), DType::I32, {batch});
    Tensor tout(dout.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, batch});
    const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
        op_geometry(geometry), storage, envelope, batch, width, width, execution);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    const Tensor tplaces(dplaces.data(), DType::I32, {width, batch});
    const Tensor* const beside = test_case.sides.empty() ? nullptr : &tplaces;
    const bool masked          = test_case.graph_replay || beside != nullptr ||
                        std::any_of(test_case.valid_columns.begin(), test_case.valid_columns.end(),
                                    [&](int count) { return count != width; });
    const auto launch = [&] {
        ops::causal_softmax_attention(tq, tk, tv, tp, masked ? tvalid : Tensor{}, tlanes,
                                      op_geometry(geometry), kAttentionScale, cache.view(),
                                      envelope, workspace, tout, execution, nullptr, beside);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    auto valid = test_case.valid_columns, lanes = test_case.table_rows;
    std::vector<int> positions(columns);
    int failures = 0;
    for (int phase = 0; phase < (test_case.graph_replay ? 3 : 1); ++phase) {
        if (!graph_limits.empty()) envelope.max_visible_keys = graph_limits[phase];
        const auto& contexts = test_case.replay_contexts.empty() ? test_case.contexts
                                                                 : test_case.replay_contexts[phase];
        if (phase) {
            for (auto& x : q) x *= -0.5f;
            for (auto& x : k) x *= -0.5f;
            for (auto& x : v) x *= -0.5f;
            round_to_bf16(q);
            round_to_bf16(k);
            round_to_bf16(v);
            std::rotate(lanes.begin(), lanes.begin() + 1, lanes.end());
            for (auto& count : valid) count = (count + 1) % (width + 1);
        }
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < width; ++j)
                positions[b * width + j] =
                    valid[b] == 0 ? 0 : contexts[b] + std::min(j, valid[b] - 1);
        // A side column takes the place of a column of its chain past the first, or the first's.
        std::vector<int> places = positions;
        if (beside) {
            for (int b = 0; b < batch; ++b) {
                const int chain = std::max(1, valid[b] - test_case.sides[b]);
                for (int j = chain; j < valid[b]; ++j)
                    places[b * width + j] = contexts[b] + (7 * j + 3 * b + phase) % chain;
            }
        }
        const auto q_bits = to_bf16_bits(q), k_bits = to_bf16_bits(k), v_bits = to_bf16_bits(v);
        dq.copy_from_host(q_bits.data(), q_bits.size() * 2);
        dk.copy_from_host(k_bits.data(), k_bits.size() * 2);
        dv.copy_from_host(v_bits.data(), v_bits.size() * 2);
        dp.copy_from_host(positions.data(), positions.size() * 4);
        dplaces.copy_from_host(places.data(), places.size() * 4);
        dvalid.copy_from_host(valid.data(), batch * 4);
        dlanes.copy_from_host(lanes.data(), batch * 4);
        dout.fill(0xff);
        scratch.fill(phase ? 0xa5 : 0x5a);
        cuda_synchronize();
        const auto before = cache.snapshot_bytes();
        if (control) control->copy_from(cache);
        std::vector<double> reference(q.size(), 0.0);
        for (int b = 0; b < batch; ++b)
            if (valid[b]) {
                const std::vector<int> row_positions(positions.begin() + b * width,
                                                     positions.begin() + b * width + valid[b]);
                auto row_q = extract_request_columns(q, q_column_elements, width, b, valid[b]);
                auto row_k = extract_request_columns(k, kv_column_elements, width, b, valid[b]);
                auto row_v = extract_request_columns(v, kv_column_elements, width, b, valid[b]);
                append_cache(expected[lanes[b]], row_k, row_v, row_positions);
                const std::vector<int> row_places(places.begin() + b * width,
                                                  places.begin() + b * width + valid[b]);
                insert_request_columns(
                    ideal_attention(row_q, expected[lanes[b]], row_positions, row_places),
                    q_column_elements, width, b, reference);
            }
        if (test_case.graph_replay && (phase == 0 || !graph_limits.empty())) {
            launch();
            cuda_synchronize(
                execution.stream); // Warm lazy CUDA attributes; repeated append is idempotent.
            definition.capture(execution.stream, launch);
            if (graph.ready())
                graph.update(definition);
            else
                graph.instantiate(definition);
            dout.fill(0xff);
            scratch.fill(0x5a);
            cuda_synchronize();
        }
        if (test_case.graph_replay)
            graph.launch(execution.stream);
        else
            launch();
        cuda_synchronize(execution.stream);
        const std::string label = std::string(beside ? "side columns " : "causal batch ") +
                                  geometry.name + " " + cache_name(storage) +
                                  " W=" + std::to_string(width) + " B=" + std::to_string(batch) +
                                  " phase=" + std::to_string(phase);
        const auto output = copy_from_guarded<std::uint16_t>(dout, q.size());
        failures += verify_attention(label, bf16_bits_to_double(output), reference,
                                     attention_criterion(storage));
        failures += verify_invalid_columns_zero(label, output, geometry, width, valid);
        failures += cache.verify(label, expected);
        failures += cache.verify_untouched(label, before, positions, lanes, valid, width);
        if (control) {
            for (int b = 0; b < batch; ++b)
                if (valid[b]) {
                    Tensor ck(static_cast<std::uint16_t*>(dk.data()) +
                                  b * width * kv_column_elements,
                              DType::BF16, {kHeadDim, geometry.kv_heads, valid[b]});
                    Tensor cv(static_cast<std::uint16_t*>(dv.data()) +
                                  b * width * kv_column_elements,
                              DType::BF16, {kHeadDim, geometry.kv_heads, valid[b]});
                    Tensor cp(static_cast<int*>(dp.data()) + b * width, DType::I32, {valid[b]});
                    ops::kv_cache_append(ck, cv, cp, control->single_view(lanes[b]),
                                         execution.stream);
                }
            cuda_synchronize(execution.stream);
            const auto actual = cache.snapshot_bytes(), standalone = control->snapshot_bytes();
            for (int plane = 0; plane < 4; ++plane)
                failures += verify_exact(
                    (label + " standalone parity plane=" + std::to_string(plane)).c_str(),
                    actual[plane], standalone[plane]);
        }
        failures += verify_input(label + " q unchanged", dq, q_bits) +
                    verify_input(label + " k unchanged", dk, k_bits) +
                    verify_input(label + " v unchanged", dv, v_bits);
        failures += verify_positions(label + " positions unchanged", dp, positions) +
                    verify_positions(label + " places unchanged", dplaces, places) +
                    verify_positions(label + " counts unchanged", dvalid, valid) +
                    verify_positions(label + " lanes unchanged", dlanes, lanes);
        failures += dout.verify_guards(label) + scratch.verify_guards(label);
        if (workspace.used() != 0 || workspace.peak_used() > capacity) {
            std::cerr << label << ": workspace mismatch\n";
            ++failures;
        }

        // The prompt kernel and the invariant routes know one chain a row: the Op refuses the
        // side columns there, whatever the storage.
        if (beside) {
            const auto refused = [&] {
                try {
                    launch();
                } catch (const std::invalid_argument&) { return true; }
                return false;
            };
            const bool prefill = [&] {
                const ops::ScopedPrefillRoutes profile(true);
                return refused();
            }();
            const bool invariant = [&] {
                const ops::ScopedInvariantRoutes profile(true);
                return refused();
            }();
            if (!prefill || !invariant) {
                std::cerr << label << ": side columns accepted under the "
                          << (prefill ? "invariant" : "prefill") << " route profile\n";
                ++failures;
            }
        }

        // Handing the Op a gate must produce exactly what applying sigmoid_mul afterwards
        // produces -- on the route that folds the multiply into the reduce epilogue and on the
        // routes that fall back to the standalone kernel alike. Re-running the Op is safe:
        // appending the same k/v to the same rows again leaves the cache byte-identical, which
        // the standalone-parity check above has just established.
        {
            const auto gate_bits =
                to_bf16_bits(make_bf16_values(q.size(), test_case.seed + 97u, -3.0F, 3.0F));
            GuardedDeviceBuffer dgate(gate_bits.size() * sizeof(std::uint16_t));
            GuardedDeviceBuffer dexpected(output.size() * sizeof(std::uint16_t));
            dgate.copy_from_host(gate_bits.data(), gate_bits.size() * sizeof(std::uint16_t));
            dexpected.copy_from_host(output.data(), output.size() * sizeof(std::uint16_t));
            Tensor tgate(dgate.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, batch});
            Tensor texpected(dexpected.data(), DType::BF16,
                             {kHeadDim, geometry.q_heads, width, batch});
            // The reference is a second ungated run of the Op, not the first run's output: that
            // separates "the gate is exact" from "the Op repeats itself", and only the first is
            // what this check is about.
            ops::causal_softmax_attention(tq, tk, tv, tp, masked ? tvalid : Tensor{}, tlanes,
                                          op_geometry(geometry), kAttentionScale, cache.view(),
                                          envelope, workspace, texpected, execution, nullptr,
                                          beside);
            cuda_synchronize(execution.stream);
            failures +=
                verify_exact((label + " ungated repeat").c_str(),
                             copy_from_guarded<std::uint16_t>(dexpected, output.size()), output);
            ops::sigmoid_mul(tgate, texpected, execution.stream);
            ops::causal_softmax_attention(tq, tk, tv, tp, masked ? tvalid : Tensor{}, tlanes,
                                          op_geometry(geometry), kAttentionScale, cache.view(),
                                          envelope, workspace, tout, execution, &tgate, beside);
            cuda_synchronize(execution.stream);
            const auto gated_output = copy_from_guarded<std::uint16_t>(dout, q.size());
            failures += verify_exact((label + " fused gate").c_str(), gated_output,
                                     copy_from_guarded<std::uint16_t>(dexpected, output.size()));
            // Both checks above compare production against production, so an error shared by the
            // attention result, the sigmoid or the BF16 boundary would pass them. This one does
            // not: the gated output is qualified against the same FP64 attention oracle the
            // ungated output is judged by, multiplied by a host sigmoid of the gate.
            std::vector<double> gated_reference(reference.size());
            for (std::size_t i = 0; i < gated_reference.size(); ++i)
                gated_reference[i] =
                    reference[i] / (1.0 + std::exp(-double(bf16_to_f32(gate_bits[i]))));
            failures += verify_attention(label + " fused gate against the oracle",
                                         bf16_bits_to_double(gated_output), gated_reference,
                                         gated_attention_criterion(storage));
            failures += dgate.verify_guards((label + " fused gate input").c_str());
            failures += dout.verify_guards((label + " fused gate output").c_str());
        }
    }
    return failures;
}

int report_quantization_quality(KvCacheStorage storage, std::uint32_t seed) {
    const Geometry& geometry       = kGeometries[0];
    constexpr std::int32_t tokens  = 6;
    constexpr std::int32_t base    = 61;
    constexpr std::int32_t context = 128;
    const std::size_t q_elements   = static_cast<std::size_t>(kHeadDim) * geometry.q_heads * tokens;
    const std::size_t kv_elements = static_cast<std::size_t>(kHeadDim) * geometry.kv_heads * tokens;
    std::vector<float> q          = make_bf16_values(q_elements, seed, -0.25f, 0.25f);
    std::vector<float> k          = make_bf16_values(kv_elements, seed + 1u, -0.25f, 0.25f);
    std::vector<float> v          = make_bf16_values(kv_elements, seed + 2u, -1.0f, 1.0f);
    inject_codec_edges(geometry, tokens, k, v);
    std::vector<std::int32_t> positions(tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        positions[static_cast<std::size_t>(token)] = base + token;
    }

    // Both fixtures start from the same public BF16 logical cache. The first oracle applies the
    // target codec exactly; the second evaluates the corresponding unquantized BF16/FP64
    // attention formula. This evidence is deliberately independent of production output.
    HostCache represented = make_cache(geometry, storage, context, seed + 10u);
    HostCache unquantized = make_cache(geometry, KvCacheStorage::BFloat16, context, seed + 10u);
    append_cache(represented, k, v, positions);
    append_cache(unquantized, k, v, positions);
    const std::vector<double> quantized_output = ideal_attention(q, represented, positions);
    const std::vector<double> bf16_output      = ideal_attention(q, unquantized, positions);

    double sum_abs       = 0.0;
    double sum_sq        = 0.0;
    double reference_sq  = 0.0;
    double maximum_error = 0.0;
    for (std::size_t i = 0; i < quantized_output.size(); ++i) {
        const double error = quantized_output[i] - bf16_output[i];
        sum_abs += std::abs(error);
        sum_sq += error * error;
        reference_sq += bf16_output[i] * bf16_output[i];
        maximum_error = std::max(maximum_error, std::abs(error));
    }
    const double count         = static_cast<double>(quantized_output.size());
    const double mae           = sum_abs / count;
    const double rmse          = std::sqrt(sum_sq / count);
    const double reference_rms = std::sqrt(reference_sq / count);
    const double relative_rmse = reference_rms == 0.0 ? 0.0 : rmse / reference_rms;
    if (!std::isfinite(mae) || !std::isfinite(rmse) || !std::isfinite(relative_rmse) ||
        !std::isfinite(maximum_error)) {
        std::cerr << cache_name(storage)
                  << " quantization quality produced non-finite statistics\n";
        return 1;
    }
    std::cout << cache_name(storage) << " quantized-vs-bf16 oracle quality" << " mae=" << mae
              << " rmse=" << rmse << " rel_rmse=" << relative_rmse << " max_abs=" << maximum_error
              << '\n';
    return 0;
}

int run_quantized_batch_cases(DeviceExecutionView execution, KvCacheStorage storage,
                              std::uint32_t seed) {
    int failures = 0;
    failures += run_batch_case(execution, kGeometries[0], storage,
                               {1, {63}, {1}, {0}, MappingPattern::Identity, seed});
    failures +=
        run_batch_case(execution, kGeometries[1], storage,
                       {6, {61, 127}, {6, 3}, {1, 0}, MappingPattern::Fragmented, seed + 1u});
    failures += run_batch_case(
        execution, kGeometries[0], storage,
        {6, {0, 63, 127, 2048}, {1, 6, 0, 3}, {2, 0, 3, 1}, MappingPattern::Fragmented, seed + 2u});
    failures += run_batch_case(execution, kGeometries[1], storage,
                               {1,
                                {0, 1, 63, 64, 127, 128, 2048, 8191},
                                {1, 1, 1, 1, 1, 1, 1, 1},
                                {7, 0, 5, 2, 6, 1, 4, 3},
                                MappingPattern::Fragmented,
                                seed + 3u});
    if (storage == KvCacheStorage::Nvfp4Group16) {
        failures += run_batch_case(execution, kGeometries[0], storage,
                                   {12,
                                    {0, 17, 61, 127, 0, 128, 63, 31},
                                    {12, 11, 1, 0, 7, 3, 0, 12},
                                    {7, 0, 4, 2, 6, 1, 5, 3},
                                    MappingPattern::Fragmented,
                                    seed + 4u,
                                    true});
    }
    return failures;
}

int run_verify_width_cases(DeviceExecutionView execution, KvCacheStorage storage) {
    constexpr int order[]{7, 0, 4, 2, 6, 1, 5, 3};
    int failures   = 0;
    const auto run = [&](int width, int batch, int base, bool graph) {
        BatchAttentionCase c{width,
                             {},
                             {},
                             {},
                             MappingPattern::Fragmented,
                             static_cast<unsigned>(1700 + width + 31 * batch),
                             graph};
        for (int b = 0; b < batch; ++b) {
            c.contexts.push_back(base + (b % 3 == 0 ? 0 : b % 3 == 1 ? 17 : 61));
            c.valid_columns.push_back(b % 4 == 0   ? width
                                      : b % 4 == 1 ? width - 1
                                      : b % 4 == 2 ? 1
                                                   : 0);
            c.table_rows.push_back(order[b]);
        }
        return run_batch_case(execution, kGeometries[0], storage, c);
    };
    for (int width = 2; width <= 16; ++width)
        for (int batch : {1, 8}) failures += run(width, batch, 0, false);
    for (int width : {2, 8, 16})
        for (int batch = 2; batch <= 7; ++batch) failures += run(width, batch, 0, false);
    for (int width : {7, 8, 9, 16})
        for (int batch : {1, 8}) failures += run(width, batch, 127, true);
    failures += run(16, 8, 2048, true);
    for (int width : {8, 9, 16}) {
        failures +=
            run_a1_case(execution, kGeometries[0], storage,
                        {width, 2048, static_cast<unsigned>(2048 + width), 1801u, false, true},
                        MappingPattern::Fragmented);
        failures +=
            run_a3_case(execution, kGeometries[0], storage,
                        {width, 8192, static_cast<unsigned>(8192 + width), 1802u, false, true},
                        MappingPattern::Fragmented);
    }

    return failures;
}

// Side drafts of a verify: every width of a round, one row and several, a row without any, one
// whose chain is a single column, one without a live column; windows shorter than a split and over
// several.
int run_side_cases(DeviceExecutionView execution, KvCacheStorage storage) {
    int failures = 0;
    for (int width = 2; width <= 16; ++width) {
        const Geometry& geometry = kGeometries[width % std::size(kGeometries)];
        BatchAttentionCase one{
            width, {width % 2 == 0 ? 0 : 1023 + width}, {width},
            {0},   MappingPattern::Fragmented,          static_cast<unsigned>(3000 + width)};
        one.sides = {width / 2};
        failures += run_batch_case(execution, geometry, storage, one);
    }
    for (const Geometry& geometry : kGeometries) {
        BatchAttentionCase rows{16,
                                {0, 61, 2041, 127, 63, 4095, 0, 511},
                                {16, 9, 12, 0, 7, 16, 2, 1},
                                {7, 0, 4, 2, 6, 1, 5, 3},
                                MappingPattern::Fragmented,
                                3100u,
                                true};
        rows.sides = {10, 0, 6, 0, 6, 11, 1, 0};
        failures += run_batch_case(execution, geometry, storage, rows);
        BatchAttentionCase deep{9, {40000}, {9}, {0}, MappingPattern::Fragmented, 3101u};
        deep.sides = {3};
        failures += run_batch_case(execution, geometry, storage, deep);
    }
    return failures;
}

int run_batch_cases(DeviceExecutionView execution, KvCacheStorage storage) {
    int failures = 0;
    failures += run_batch_case(execution, kGeometries[0], storage,
                               {16, {0}, {0}, {0}, MappingPattern::Fragmented, 1501u});
    failures += run_batch_case(execution, kGeometries[0], storage,
                               {16, {0}, {1}, {0}, MappingPattern::Fragmented, 1502u});
    if (storage == KvCacheStorage::BFloat16) {
        failures += run_batch_case(execution, kGeometries[0], storage,
                                   {16, {49}, {7}, {0}, MappingPattern::Identity, 500u});
        failures +=
            run_batch_case(execution, kGeometries[0], storage,
                           {1, {63, 2048}, {1, 1}, {1, 0}, MappingPattern::Fragmented, 501u});
        failures +=
            run_batch_case(execution, kGeometries[1], storage,
                           {16, {49, 2041}, {16, 7}, {1, 0}, MappingPattern::Identity, 504u});
    } else if (storage == KvCacheStorage::Int8Group64) {
        failures += run_batch_case(execution, kGeometries[0], storage,
                                   {6, {127}, {3}, {0}, MappingPattern::Identity, 499u});
        failures += run_batch_case(execution, kGeometries[1], storage,
                                   {1,
                                    {0, 31, 63, 127, 511, 1023, 2047, 4095},
                                    {1, 1, 1, 1, 1, 1, 1, 1},
                                    {7, 0, 5, 2, 6, 1, 4, 3},
                                    MappingPattern::Identity,
                                    502u});
        failures += run_batch_case(
            execution, kGeometries[0], storage,
            {6, {61, 127, 511}, {6, 3, 0}, {2, 0, 1}, MappingPattern::Fragmented, 503u});
    } else if (storage == KvCacheStorage::Fp8E4M3Row256) {
        failures += run_batch_case(
            execution, kGeometries[0], storage,
            {6, {61, 127, 511}, {6, 3, 0}, {2, 0, 1}, MappingPattern::Fragmented, 505u});
    }
    return failures;
}

int run_geometry(DeviceExecutionView execution, const Geometry& geometry, KvCacheStorage storage) {
    int failures = 0;
    for (const MappingPattern mapping :
         {MappingPattern::Identity, MappingPattern::Offset, MappingPattern::Fragmented}) {
        failures += run_a1_case(execution, geometry, storage, {6, 61, 67, 190u}, mapping);
        failures += run_a3_case(execution, geometry, storage, {1, 128, 129, 191u}, mapping);
    }

    const AttentionCase a1_cases[] = {
        {1, 0, 1, 201u},    {6, 17, 23, 202u},   {7, 17, 512, 203u},
        {17, 31, 48, 204u}, {66, 63, 129, 205u},
    };
    for (const AttentionCase& test_case : a1_cases) {
        failures += run_a1_case(execution, geometry, storage, test_case, MappingPattern::Identity);
    }

    const AttentionCase a3_cases[] = {
        {1, 31, 32, 301u},
        {7, 17, 512, 302u},
        {17, 31, 48, 303u},
    };
    for (const AttentionCase& test_case : a3_cases) {
        failures += run_a3_case(execution, geometry, storage, test_case, MappingPattern::Identity);
    }

    if (geometry.q_heads == 16) {
        // Wider resource bounds must not change the positions-based mathematical result.
        failures +=
            run_a1_case(execution, geometry, storage, {7, 17, 513, 401u}, MappingPattern::Identity);
        failures +=
            run_a3_case(execution, geometry, storage, {7, 17, 513, 402u}, MappingPattern::Identity);
        failures += run_a3_case(execution, geometry, storage, {16, 17, 1024, 403u},
                                MappingPattern::Identity);
        failures += run_a3_case(execution, geometry, storage, {16, 17, 1025, 404u},
                                MappingPattern::Identity);
    }

    return failures;
}

// A fixed-width call keeps update-compatible execution across short and
// long envelopes. Verify each replay against the independent oracle.
int run_graph_envelope_cases(DeviceExecutionView execution, KvCacheStorage storage) {
    int failures = 0;
    constexpr std::array<std::uint32_t, 5> short_limits{64, 128, 2048, 64, 2048};
    constexpr std::array<std::uint32_t, 4> long_limits{32769, 65536, 131072, 32769};
    for (const auto& geometry : kGeometries) {
        for (int width : {1, 4, 8, 16})
            failures += run_a1_case(execution, geometry, storage, {width, 17, 2048, 965u},
                                    MappingPattern::Fragmented, {}, short_limits);
        failures += run_a1_case(execution, geometry, storage, {1, 32768, 131072, 966u},
                                MappingPattern::Fragmented, {}, long_limits);
        BatchAttentionCase replay{16,
                                  {17, 31, 0},
                                  {7, 16, 0},
                                  {2, 0, 1},
                                  MappingPattern::Fragmented,
                                  967u,
                                  true,
                                  {{17, 31, 0}, {32764, 8192, 127}, {127, 17, 0}}};
        failures += run_batch_case(execution, geometry, storage, replay, 65536);
        constexpr std::array<std::uint32_t, 3> batch_limits{64, 65536, 256};
        failures += run_batch_case(execution, geometry, storage, replay, 65536, batch_limits);
        // Exercise the packed gated merge with a live split count that
        // changes under capture, a masked tail and a disabled request.
        BatchAttentionCase panels{6,
                                  {0, 60, 127, 17, 0, 61, 128, 253},
                                  {6, 3, 5, 6, 0, 1, 4, 6},
                                  {7, 6, 5, 4, 3, 2, 1, 0},
                                  MappingPattern::Fragmented,
                                  8967u,
                                  true,
                                  {{0, 60, 127, 17, 0, 61, 128, 253},
                                   {510, 255, 0, 513, 62, 1, 61, 129},
                                   {7, 3, 125, 64, 0, 5, 15, 2}}};
        failures += run_batch_case(execution, geometry, storage, panels, 2048);
    }
    return failures;
}

int run_quantized_causal_cases(DeviceExecutionView execution, KvCacheStorage storage) {
    int failures = 0;
    for (const Geometry& geometry : kGeometries) {
        // An early row in the second key tile can see none of its keys.
        if (storage == KvCacheStorage::Fp8E4M3Row256 ||
            storage == KvCacheStorage::Fp8KeyNvfp4Value) {
            failures += run_a1_case(execution, geometry, storage, {7, 124, 192, 2717u},
                                    MappingPattern::Offset);
            failures += run_a3_case(execution, geometry, storage, {4, 126, 192, 2718u},
                                    MappingPattern::Fragmented);
        }
        // Odd query tiles with a rounded final row group across a page.
        if (storage == KvCacheStorage::Fp8E4M3Row256 ||
            storage == KvCacheStorage::Fp8KeyNvfp4Value) {
            failures += run_a1_case(execution, geometry, storage, {3, 63, 128, 2517u},
                                    MappingPattern::Fragmented);
            failures += run_a3_case(execution, geometry, storage, {5, 62, 128, 2518u},
                                    MappingPattern::Fragmented);
        }
        if (storage == KvCacheStorage::Int8Group64) {
            // INT8 grouped decode loads a zero-filled V tail as a complete tile.
            // Cover the last key on a page, a partial tile and a masked replay.
            failures += run_a1_case(execution, geometry, storage, {1, 62, 128, 2851u},
                                    MappingPattern::Fragmented);
            failures += run_a3_case(execution, geometry, storage, {2, 63, 128, 2852u},
                                    MappingPattern::Fragmented);
            failures += run_batch_case(
                execution, geometry, storage,
                {6, {65, 123, 61}, {0, 3, 6}, {2, 0, 1}, MappingPattern::Fragmented, 2853u, true});
        }
        // Grouped/parallel and decode/prefill width boundaries remain independent
        // of context length, for both public entries.
        constexpr int grouped_limit = 8;
        for (int width : {grouped_limit - 1, grouped_limit, grouped_limit + 1, 15, 16, 17}) {
            failures += run_a1_case(execution, geometry, storage, {width, 17, 64, 600u},
                                    MappingPattern::Fragmented);
            failures += run_a3_case(execution, geometry, storage, {width, 17, 64, 600u},
                                    MappingPattern::Fragmented);
        }
        failures += run_a1_case(execution, geometry, storage, {65, 63, 192, 601u},
                                MappingPattern::Fragmented);
        failures += run_a3_case(execution, geometry, storage, {65, 63, 192, 602u},
                                MappingPattern::Fragmented);
        failures += run_a1_case(execution, geometry, storage, {1, 128, 192, 603u},
                                MappingPattern::Fragmented);
        failures +=
            run_a3_case(execution, geometry, storage, {1, 128, 192, 604u}, MappingPattern::Offset);
        failures += run_a1_case(execution, geometry, storage, {6, 61, 192, 605u},
                                MappingPattern::Fragmented);
    }
    failures += run_a3_case(execution, kGeometries[0], storage, {3, 63, 192, 606u},
                            MappingPattern::Identity);
    failures += run_a1_case(execution, kGeometries[0], storage, {1, 16384, 16385, 607u},
                            MappingPattern::Fragmented);
    // Partial query tiles, device metadata updates and large production prefill rows.
    for (const auto& geometry : kGeometries) {
        failures += run_a1_case(execution, geometry, storage, {16, 1024, 4096, 608u, false, true},
                                MappingPattern::Fragmented);
        failures += run_a3_case(execution, geometry, storage, {13, 513, 8192, 609u, false, true},
                                MappingPattern::Fragmented);
        failures += run_batch_case(
            execution, geometry, storage,
            {16, {17, 1025, 64}, {0, 7, 16}, {2, 0, 1}, MappingPattern::Fragmented, 610u, true});
        const std::array<int, 4> queries{0, 63, 64, 1023};
        failures += run_a1_case(execution, geometry, storage, {1024, 8192, 9216, 611u},
                                MappingPattern::Fragmented, queries);
        if (storage == KvCacheStorage::Fp8E4M3Row256 ||
            storage == KvCacheStorage::Fp8KeyNvfp4Value) {
            // Ragged prefill, changing page metadata, and wholly masked query tiles.
            failures += run_batch_case(execution, geometry, storage,
                                       {129,
                                        {17},
                                        {65},
                                        {0},
                                        MappingPattern::Fragmented,
                                        619u,
                                        true,
                                        {{17}, {1025}, {63}}},
                                       2048);
            const std::array<int, 3> tail_queries{0, 127, 128};
            failures += run_a3_case(execution, geometry, storage, {129, 8192, 8321, 620u},
                                    MappingPattern::Fragmented, tail_queries);
        }
        failures += run_a1_case(execution, geometry, storage, {1, 63, 64, 612u, false, true},
                                MappingPattern::Fragmented);
        failures += run_a3_case(execution, geometry, storage, {1, 0, 1, 613u, false, true},
                                MappingPattern::Fragmented);
        failures += run_batch_case(
            execution, geometry, storage,
            {1, {0, 31, 63}, {0, 1, 1}, {2, 0, 1}, MappingPattern::Fragmented, 614u, true});
    }
    failures += run_a3_case(execution, kGeometries[1], storage, {7, 511, 8192, 615u, false, true},
                            MappingPattern::Fragmented);
    failures += run_batch_case(
        execution, kGeometries[1], storage,
        {7, {17, 4097, 64}, {0, 5, 7}, {2, 0, 1}, MappingPattern::Fragmented, 616u, true});
    // A long batch gives each grouped CTA more pages than the old staged table
    // could hold. Exercise live lengths, empty rows and remapping in one capture.
    failures += run_batch_case(execution, kGeometries[0], storage,
                               {8,
                                {32768, 8192, 1024, 127, 61, 1, 0, 2048},
                                {1, 2, 0, 8, 4, 1, 0, 3},
                                {7, 0, 5, 2, 6, 1, 4, 3},
                                MappingPattern::Fragmented,
                                617u,
                                true});
    // Full batches use the unmasked standalone append before parallel query tiles.
    for (const auto& geometry : kGeometries)
        failures += run_batch_case(execution, geometry, storage,
                                   {16,
                                    {128, 64, 32, 8, 2, 17, 63, 127},
                                    {16, 16, 16, 16, 16, 16, 16, 16},
                                    {7, 0, 5, 2, 6, 1, 4, 3},
                                    MappingPattern::Fragmented,
                                    618u});
    return failures;
}

int run_nvfp4_cases(DeviceExecutionView execution) {
    int failures = 0;
    for (const Geometry& geometry : kGeometries) {
        failures += run_a1_case(execution, geometry, KvCacheStorage::Nvfp4Group16, {1, 0, 1, 701u},
                                MappingPattern::Identity);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {1, 64, 65, 702u}, MappingPattern::Fragmented);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {1, 32, 33, 707u, true}, MappingPattern::Identity);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {1, 1, 2, 708u, true}, MappingPattern::Identity);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {1, 7, 8, 709u, true}, MappingPattern::Identity);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {1, 15, 16, 710u, true}, MappingPattern::Identity);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {1, 31, 32, 711u, true}, MappingPattern::Identity);
        failures += run_a1_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {6, 61, 192, 703u}, MappingPattern::Fragmented);
        failures += run_a1_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {64, 0, 128, 704u}, MappingPattern::Fragmented);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {65, 63, 192, 705u}, MappingPattern::Offset);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Nvfp4Group16,
                                {1, 2048, 2049, 706u}, MappingPattern::Fragmented);
    }
    failures += run_a1_case(execution, kGeometries[0], KvCacheStorage::Nvfp4Group16,
                            {1, 64, 65, 712u, false, true}, MappingPattern::Fragmented);
    failures += run_a3_case(execution, kGeometries[0], KvCacheStorage::Nvfp4Group16,
                            {1, 64, 65, 713u, false, true}, MappingPattern::Fragmented);
    failures += run_a1_case(execution, kGeometries[1], KvCacheStorage::Nvfp4Group16,
                            {5, 17, 22, 714u}, MappingPattern::Identity);
    failures += run_a1_case(execution, kGeometries[1], KvCacheStorage::Nvfp4Group16,
                            {7, 17, 24, 715u}, MappingPattern::Identity);
    failures += run_a1_case(execution, kGeometries[1], KvCacheStorage::Nvfp4Group16,
                            {7, 511, 518, 716u}, MappingPattern::Fragmented);
    failures += run_a3_case(execution, kGeometries[1], KvCacheStorage::Nvfp4Group16,
                            {1, 8191, 8192, 717u}, MappingPattern::Fragmented);
    failures += run_a3_case(execution, kGeometries[1], KvCacheStorage::Nvfp4Group16,
                            {1, 16383, 16384, 718u}, MappingPattern::Fragmented);
    failures += run_a3_case(execution, kGeometries[1], KvCacheStorage::Nvfp4Group16,
                            {1, 65535, 65536, 719u}, MappingPattern::Fragmented);
    return failures;
}

// The slab kernel (nvfp4/slab_mma.cuh, #849) serves the decode widths whose query rows fit one n8
// tile (W = 1 on every geometry, W = 2 at four query heads per KV head) on sm_80 and later; other
// builds run these cases on the grouped kernel. The contexts sit on both sides of a 16-key slab, of
// the eight warps' 128 keys, of a 64-key page and of the 512-key boundaries. The SM counts give the
// device's wave partition and those of the RTX 3060 (28) and RTX 5090 (170): splits of whole slabs
// that leave a CTA's warps unequal slab counts, and splits whose last slab is partial.
int run_nvfp4_slab_cases(DeviceExecutionView execution) {
    constexpr KvCacheStorage storage = KvCacheStorage::Nvfp4Group16;
    constexpr int kBases[]           = {0, 15, 16, 127, 128, 511, 512, 1023, 1024, 4095};
    int failures                     = 0;
    std::uint32_t seed               = 730u;
    for (const Geometry& geometry : kGeometries) {
        const int widest = geometry.q_heads / geometry.kv_heads <= 4 ? 2 : 1;
        for (const int sms : {execution.multiprocessor_count, 28, 170}) {
            const DeviceExecutionView partitioned{execution.stream, sms};
            for (const int base : kBases)
                failures += run_a3_case(partitioned, geometry, storage,
                                        {1, base, static_cast<std::uint32_t>(base + 1), seed++},
                                        MappingPattern::Fragmented);
            for (int width = 1; width <= widest; ++width)
                failures +=
                    run_a1_case(partitioned, geometry, storage,
                                {width, 1001, 1001u + width, seed++}, MappingPattern::Fragmented);
            // W = 2 (eight rows, the MTP verify width at four query heads per KV head) on both
            // sides of the warps' 128 keys and of 1024.
            if (widest == 2)
                for (const int base : {127, 128, 1023, 1024})
                    failures += run_a3_case(partitioned, geometry, storage,
                                            {2, base, static_cast<std::uint32_t>(base + 2), seed++},
                                            MappingPattern::Fragmented);
        }
    }
    // The census depths on the RTX 5090's partition: 42 splits of 32-33 slabs over four KV heads.
    failures += run_a3_case({execution.stream, 170}, kGeometries[3], storage,
                            {1, 21960, 21961u, seed++}, MappingPattern::Fragmented);
    failures += run_a1_case({execution.stream, 170}, kGeometries[2], storage,
                            {2, 7841, 7843u, seed++}, MappingPattern::Fragmented);
    return failures;
}

int run_k8v4_cases(DeviceExecutionView execution) {
    int failures = 0;
    // The grouped append writes the same rotated rows as standalone append.
    // Exercise one and two score tiles, a split page and an inactive lane.
    failures += run_a1_case(execution, kGeometries[1], KvCacheStorage::Fp8KeyNvfp4Value,
                            {2, 63, 193, 857u}, MappingPattern::Fragmented);
    failures += run_batch_case(
        execution, kGeometries[1], KvCacheStorage::Fp8KeyNvfp4Value,
        {4, {62, 127, 0, 2047}, {4, 3, 0, 4}, {2, 0, 3, 1}, MappingPattern::Fragmented, 858u});
    // Four warp pairs serve eight tokens in two turns.
    failures += run_a1_case(execution, kGeometries[3], KvCacheStorage::Fp8KeyNvfp4Value,
                            {8, 61, 129, 859u}, MappingPattern::Fragmented);
    // The first tiled width and the last compact grid plus one token.
    for (const Geometry& g : kGeometries) {
        for (int width : {81, 4096 / g.q_heads, 4096 / g.q_heads + 1}) {
            const std::array<int, 3> rows{0, width / 2, width - 1};
            failures += run_a3_case(execution, g, KvCacheStorage::Fp8KeyNvfp4Value,
                                    {width, 1535, 4096, 856u}, MappingPattern::Fragmented, rows);
        }
    }
    for (const Geometry& geometry : kGeometries) {
        failures += run_a1_case(execution, geometry, KvCacheStorage::Fp8KeyNvfp4Value,
                                {1, 0, 1, 801u}, MappingPattern::Identity);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Fp8KeyNvfp4Value,
                                {1, 64, 65, 802u}, MappingPattern::Fragmented);
        failures += run_a1_case(execution, geometry, KvCacheStorage::Fp8KeyNvfp4Value,
                                {6, 61, 192, 803u}, MappingPattern::Fragmented);
        failures += run_a1_case(execution, geometry, KvCacheStorage::Fp8KeyNvfp4Value,
                                {64, 0, 128, 804u}, MappingPattern::Fragmented);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Fp8KeyNvfp4Value,
                                {65, 63, 192, 805u}, MappingPattern::Offset);
        failures += run_a3_case(execution, geometry, KvCacheStorage::Fp8KeyNvfp4Value,
                                {1, 2048, 2049, 806u}, MappingPattern::Fragmented);
    }
    failures += run_a1_case(execution, kGeometries[0], KvCacheStorage::Fp8KeyNvfp4Value,
                            {1, 64, 65, 807u, false, true}, MappingPattern::Fragmented);
    failures += run_a3_case(execution, kGeometries[0], KvCacheStorage::Fp8KeyNvfp4Value,
                            {1, 64, 65, 808u, false, true}, MappingPattern::Fragmented);
    failures += run_a1_case(execution, kGeometries[1], KvCacheStorage::Fp8KeyNvfp4Value,
                            {5, 17, 22, 809u}, MappingPattern::Identity);
    failures += run_a1_case(execution, kGeometries[1], KvCacheStorage::Fp8KeyNvfp4Value,
                            {7, 17, 24, 810u}, MappingPattern::Identity);
    failures += run_a1_case(execution, kGeometries[1], KvCacheStorage::Fp8KeyNvfp4Value,
                            {7, 511, 518, 811u}, MappingPattern::Fragmented);
    failures += run_a3_case(execution, kGeometries[1], KvCacheStorage::Fp8KeyNvfp4Value,
                            {1, 8191, 8192, 812u}, MappingPattern::Fragmented);
    failures += run_a3_case(execution, kGeometries[1], KvCacheStorage::Fp8KeyNvfp4Value,
                            {1, 16383, 16384, 813u}, MappingPattern::Fragmented);
    failures += run_a3_case(execution, kGeometries[1], KvCacheStorage::Fp8KeyNvfp4Value,
                            {1, 65535, 65536, 814u}, MappingPattern::Fragmented);
    return failures;
}

int verify_workspace_capacity_contract(DeviceExecutionView execution, KvCacheStorage storage) {
    int failures = 0;
    constexpr ops::CausalAttentionExecutionEnvelope envelope{1, 1025};
    constexpr ops::AttentionHeadGeometry geometry{kHeadDim, 16, 2};
    const std::size_t interval = ops::causal_softmax_attention_workspace_capacity_bytes(
        geometry, storage, envelope, 1, 1, 17, execution);
    std::size_t witness = 0;
    for (std::int32_t tokens = 1; tokens <= 17; ++tokens) {
        witness = std::max(witness, ops::causal_softmax_attention_workspace_capacity_bytes(
                                        geometry, storage, envelope, 1, tokens, tokens, execution));
    }
    if (interval != witness) {
        std::cerr << "causal_softmax_attention interval capacity has no exact route witness\n";
        ++failures;
    }

    {
        // Prefill split counts can decrease as query width grows. The interval
        // query must still cover every supported point, including before a drop.
        for (const auto& item : kGeometries) {
            constexpr ops::CausalAttentionExecutionEnvelope prefill_envelope{1, 131072};
            std::size_t largest = 0;
            for (int width = 17; width <= 1025; ++width)
                largest = std::max(largest, ops::causal_softmax_attention_workspace_capacity_bytes(
                                                op_geometry(item), storage, prefill_envelope, 1,
                                                width, width, execution));
            const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
                op_geometry(item), storage, prefill_envelope, 1, 17, 1025, execution);
            if (capacity != largest) {
                std::cerr << "causal_softmax_attention prefill interval capacity mismatch\n";
                ++failures;
            }
        }
    }

    // Device capacity is a planning input. Host-only queries cover batched decode
    // and single-request prefill on several SM counts without launching synthetic devices.
    for (const int sm_count : {96, 160, 170, 192}) {
        const DeviceExecutionView capacity_execution{nullptr, sm_count};
        constexpr ops::AttentionHeadGeometry capacity_geometry{kHeadDim, 24, 4};
        constexpr ops::CausalAttentionExecutionEnvelope capacity_envelope{1, 131072};
        for (const int batch : {1, 3}) {
            const int max_width = batch == 1 ? 257 : 16;
            std::size_t largest = 0;
            for (int width = 1; width <= max_width; ++width)
                largest = std::max(largest, ops::causal_softmax_attention_workspace_capacity_bytes(
                                                capacity_geometry, storage, capacity_envelope,
                                                batch, width, width, capacity_execution));
            const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
                capacity_geometry, storage, capacity_envelope, batch, 1, max_width,
                capacity_execution);
            if (capacity != largest) {
                std::cerr << "causal_softmax_attention capacity interval mismatch for SM="
                          << sm_count << " B=" << batch << '\n';
                ++failures;
            }
        }
    }
    for (const int sm_count : {0, -1}) {
        try {
            (void)ops::causal_softmax_attention_workspace_capacity_bytes(
                geometry, storage, envelope, 1, 1, 17, {nullptr, sm_count});
            std::cerr << "causal_softmax_attention accepted a nonpositive SM count\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    }

    try {
        (void)ops::causal_softmax_attention_workspace_capacity_bytes(
            {kHeadDim, 16, 2}, storage, {1, ops::kCausalAttentionMaximumVisibleKeys}, 1, 1, 1,
            execution);
    } catch (const std::invalid_argument&) {
        std::cerr << "causal_softmax_attention rejected its maximum visible-key envelope\n";
        ++failures;
    }
    try {
        (void)ops::causal_softmax_attention_workspace_capacity_bytes(
            {kHeadDim, 16, 2}, storage, {1, ops::kCausalAttentionMaximumVisibleKeys + 1}, 1, 1, 1,
            execution);
        std::cerr << "causal_softmax_attention accepted an envelope outside the launcher domain\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

int run_numerical_profile_cases(DeviceExecutionView execution, KvCacheStorage storage) {
    int failures = 0;
    const std::array<int, 4> queries{0, 63, 128, 1023};
    for (const auto& geometry : kGeometries) {
        for (int width : {1, 16, 1024}) {
            const float amplitude = (width == 1 ? 1.0f : 1.8f) * std::sqrt(3.0f);
            failures += run_a1_case(
                execution, geometry, storage,
                {width, 8192, static_cast<unsigned>(8192 + width), 1201u, false, false, amplitude},
                MappingPattern::Fragmented,
                width == 1024 ? std::span<const int>(queries) : std::span<const int>{});
        }
    }
    failures += run_a3_case(execution, kGeometries[1], storage,
                            {1, 8192, 8193, 1202u, false, false, 1.8f * std::sqrt(3.0f)},
                            MappingPattern::Fragmented);
    return failures;
}

int run_small_prefill_cases(DeviceExecutionView execution, KvCacheStorage storage) {
    int failures = 0;
    const std::array<int, 4> append_queries{0, 7, 16, 33};
    const std::array<int, 4> cached_queries{0, 63, 64, 128};
    const std::array<int, 3> boundary_queries{0, 127, 256};
    for (const auto& geometry : kGeometries) {
        failures += run_a1_case(execution, geometry, storage, {34, 8191, 32768, 1301u, false, true},
                                MappingPattern::Fragmented, append_queries);
        failures += run_a3_case(execution, geometry, storage,
                                {129, 32768, 131072, 1302u, false, false, 1.8f * std::sqrt(3.0f)},
                                MappingPattern::Fragmented, cached_queries);
        failures += run_a3_case(execution, geometry, storage, {257, 8192, 16384, 1303u},
                                MappingPattern::Offset, boundary_queries);
        failures +=
            run_batch_case(execution, geometry, storage,
                           {65, {8191}, {17}, {0}, MappingPattern::Fragmented, 1304u}, 32768);
        if (storage == KvCacheStorage::Fp8E4M3Row256 ||
            storage == KvCacheStorage::Fp8KeyNvfp4Value) {
            failures += run_a3_case(execution, geometry, storage,
                                    {34, 8192, 32768, 1305u, false, false, 1.8f * std::sqrt(3.0f)},
                                    MappingPattern::Fragmented, append_queries);
        }
    }
    return failures;
}

// Aligned splits (the invariant profile): a token seeing v keys splits them every
// 2^aligned_key_shift(v) keys (9..14, the launches' range), whatever the call's envelope or KV row:
// the shift and split count of v do not follow the capacity a partition was planned for, at most
// 64 splits run, the capacity of a call seeing up to `maximum` keys is the most any v <= maximum
// runs (so a token's splits always fit the launch), the BF16 live partition agrees, and the 64
// consecutive columns of a token tile see at most two shifts.
int verify_aligned_position_partition() {
    using ops::detail::CausalKvPartition;
    int failures      = 0;
    const auto expect = [&](bool ok, const std::string& what) {
        if (!ok && ++failures <= 8) std::cout << "aligned position partition: " << what << "\n";
    };
    expect(CausalKvPartition::aligned_key_shift(1) == 9, "one key splits every 512 keys");
    expect(CausalKvPartition::aligned_key_shift(32768) == 9, "32768 keys split every 512 keys");
    expect(CausalKvPartition::aligned_key_shift(32769) == 10,
           "past 32768 keys split every 1024 keys");
    expect(CausalKvPartition::aligned_key_shift(262144) == 12, "256K keys split every 4096 keys");
    expect(CausalKvPartition::aligned_key_shift(1 << 20) == 14, "1M keys split every 16384 keys");
    const int longest = CausalKvPartition::kAlignedMaxVisibleKeys;
    std::vector<CausalKvPartition> plans;
    for (const int maximum : {1, 63, 64, 300, 4095, 4096, 4097, 32768, 32769, 65536, 262144,
                              longest})
        plans.push_back(CausalKvPartition::aligned_to_positions(maximum));
    const auto reference = plans.back();
    int most             = 0;
    for (int visible = 1; visible <= longest; ++visible) {
        const int shift  = CausalKvPartition::aligned_key_shift(visible);
        const int splits = reference.splits(visible);
        most             = std::max(most, splits);
        const auto where = " at " + std::to_string(visible) + " keys";
        if (shift < 9 || shift > 14 ||
            splits < 1 || splits > CausalKvPartition::kAlignedSplits ||
            splits != (visible + (1 << shift) - 1) >> shift) {
            expect(false, "shift " + std::to_string(shift) + " runs " + std::to_string(splits) +
                              " splits" + where);
            continue;
        }
        for (const auto& plan : plans)
            if (plan.splits(visible) != splits) {
                expect(false, "the plan's capacity " + std::to_string(plan.capacity) +
                                  " changes the splits" + where);
                break;
            }
        // A launch planned for any maximum >= visible holds the token's splits.
        const int capacity = CausalKvPartition::aligned_capacity(visible);
        if (capacity != most)
            expect(false, "capacity " + std::to_string(capacity) + " is not the most splits " +
                              std::to_string(most) + where);
        const auto row = CausalKvPartition::aligned_row(visible - 1);
        if (row.shift != shift || row.splits != splits)
            expect(false, "aligned_row differs" + where);
        const auto live = ops::detail::Bf16KvPartition::aligned_live(visible);
        if (live.splits != splits || live.keys_per_split != (1 << shift))
            expect(false, "the BF16 live partition differs" + where);
        if (visible + 63 <= longest &&
            CausalKvPartition::aligned_key_shift(visible + 63) > shift + 1)
            expect(false, "a 64-column tile sees three shifts" + where);
    }
    expect(CausalKvPartition::aligned_capacity(longest) == CausalKvPartition::kAlignedSplits,
           "the longest call runs 64 splits");
    return failures;
}

// The bf16 plan captures its split capacity from the envelope, while a masked row ends its live
// window up to width - 1 keys before the envelope's minimum and the rounded partition is not
// monotonic in the window. Every window a call can reach must fit the capacity (on 128 SMs
// W 11 at 2045 + 11 keys captured 22 splits and a one-column row ran 32).
int verify_bf16_partition_capacity() {
    constexpr int kMaximumReports = 8;
    const int sms                 = DeviceContext().multiprocessor_count();
    std::vector<int> widths;
    for (int width = 1; width <= 16; ++width) widths.push_back(width);
    for (int width : {32, 64, 128, 256}) widths.push_back(width);
    // Each (geometry, width) sweep is independent: the sweeps run on workers (under this thread's
    // route profile), each keeps its first reports, and they print in the serial order.
    const bool invariant     = ops::invariant_routes_active();
    const std::size_t sweeps = std::size(kGeometries) * widths.size();
    std::vector<std::vector<std::string>> reports(sweeps);
    const auto sweep = [&](const Geometry& geometry, int width, std::vector<std::string>& found) {
        for (const int loose : {0, 1000})
            for (int low = 1; low <= 70000; low += loose ? 7 : 1) {
                const auto high = static_cast<unsigned>(low + loose);
                const auto plan = ops::detail::make_bf16_kv_causal_plan(
                    geometry.q_heads, geometry.kv_heads, width, 1,
                    {static_cast<unsigned>(low), high}, sms);
                if (!plan.grouped()) continue;
                for (int window = std::max(1, low - (width - 1)); window <= static_cast<int>(high);
                     ++window) {
                    const int splits = plan.partition.live(window).splits;
                    if (splits <= plan.partition.capacity) continue;
                    found.push_back("bf16 partition capacity " + std::string(geometry.name) +
                                    " W=" + std::to_string(width) + " envelope " +
                                    std::to_string(low) + ".." + std::to_string(high) +
                                    ": window " + std::to_string(window) + " runs " +
                                    std::to_string(splits) + " splits over a capacity of " +
                                    std::to_string(plan.partition.capacity) + "\n");
                    if (found.size() >= kMaximumReports) return;
                    break;
                }
            }
    };
    parallel_ranges(std::int64_t(sweeps), 1, [&](std::int64_t first, std::int64_t last) {
        const ops::ScopedInvariantRoutes profile(invariant);
        for (auto index = first; index < last; ++index)
            sweep(kGeometries[std::size_t(index) / widths.size()],
                  widths[std::size_t(index) % widths.size()], reports[std::size_t(index)]);
    });
    int failures = 0;
    for (const auto& found : reports)
        for (const auto& report : found) {
            std::cout << report;
            if (++failures >= kMaximumReports) return failures;
        }
    return failures;
}

// The cache length of the shape cases: the request at `context` and its batch neighbours (from
// position 1000 on), each at most 1024 columns wide.
int shaped_cache_keys(int context) { return std::max(context, 1000 + 37 * 8) + 1024 + 64; }

// A request's query, key and value columns, the same at its absolute column whatever call carries
// it (row 0 is the request; the neighbours' columns follow their row).
struct ShapedColumns {
    std::vector<float> q, k, v;
};

ShapedColumns shaped_columns(const Geometry& geometry, int first, int width, int batch) {
    const std::size_t q_column  = std::size_t(kHeadDim) * geometry.q_heads;
    const std::size_t kv_column = std::size_t(kHeadDim) * geometry.kv_heads;
    const std::size_t columns   = std::size_t(width) * batch;
    ShapedColumns out{std::vector<float>(q_column * columns),
                      std::vector<float>(kv_column * columns),
                      std::vector<float>(kv_column * columns)};
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < width; ++j) {
            const std::size_t column = std::size_t(b) * width + j;
            const unsigned seed      = 9100u + 97u * b + 3u * (b == 0 ? first + j : j);
            const auto cq            = make_bf16_values(q_column, seed, -.25f, .25f);
            const auto ck            = make_bf16_values(kv_column, seed + 1u, -.25f, .25f);
            const auto cv            = make_bf16_values(kv_column, seed + 2u, -1.f, 1.f);
            std::copy(cq.begin(), cq.end(), out.q.begin() + column * q_column);
            std::copy(ck.begin(), ck.end(), out.k.begin() + column * kv_column);
            std::copy(cv.begin(), cv.end(), out.v.begin() + column * kv_column);
        }
    return out;
}

// One request's attention with its keys appended by the call: `width` columns from its column
// `first` at position context + first (those past `valid` masked), beside batch - 1 neighbours,
// after a call that appended its first `prefix` columns (a prompt cut). The BF16 bits of its
// valid columns.
struct ShapedCall {
    int width  = 4;
    int batch  = 1;
    int valid  = 4;
    int prefix = 0;
    // The keys of the session's KV row (its block-table width and envelope), as a session sizes
    // it from free memory; 0 or fewer than the cache's: the cache's own.
    int row_keys = 0;
    // The workspace's bytes; 0: what the Op's capacity query names.
    std::size_t scratch = 0;
    // The SMs that the Op is told of; 0: the card's.
    int multiprocessors = 0;
};

// The host caches of one context's shape calls: row b is make_cache(geometry, storage,
// shaped_cache_keys(context) + 3, 9300 + 3b) for every call, so each row is encoded once per
// context and every call uploads the same bytes it would have made itself (a 70K-key row took
// seconds, and a context made some forty of them).
class ShapedCaches {
public:
    ShapedCaches(const Geometry& geometry, KvCacheStorage storage, int context)
        : geometry_(geometry), storage_(storage), keys_(shaped_cache_keys(context) + 3) {}

    // The first `batch` rows.
    std::span<const HostCache> rows(int batch) {
        while (static_cast<int>(rows_.size()) < batch)
            rows_.push_back(make_cache(geometry_, storage_, keys_,
                                       9300u + 3u * static_cast<std::uint32_t>(rows_.size())));
        return std::span<const HostCache>(rows_).first(static_cast<std::size_t>(batch));
    }

private:
    const Geometry& geometry_;
    KvCacheStorage storage_;
    int keys_;
    std::vector<HostCache> rows_;
};

std::vector<std::uint16_t> shaped_request_output(const Geometry& geometry, KvCacheStorage storage,
                                                 int context, ShapedCall shape,
                                                 ShapedCaches& caches) {
    const int visible    = shaped_cache_keys(context);
    const int table_keys = std::max(visible, shape.row_keys);
    const ops::CausalAttentionExecutionEnvelope envelope{1U, std::uint32_t(table_keys)};
    const std::size_t q_column = std::size_t(kHeadDim) * geometry.q_heads;
    BatchDeviceCache cache(caches.rows(shape.batch), MappingPattern::Identity, table_keys);
    DeviceContext device;
    auto execution = device.execution_view();
    if (shape.multiprocessors > 0) execution.multiprocessor_count = shape.multiprocessors;
    const auto call = [&](int first, int width, int batch, int valid) {
        const std::size_t columns = std::size_t(width) * batch;
        const auto host           = shaped_columns(geometry, first, width, batch);
        std::vector<int> counts(batch), lanes(batch), positions(columns);
        for (int b = 0; b < batch; ++b) {
            counts[b]           = b == 0 ? valid : width;
            lanes[b]            = b;
            const int row_first = b == 0 ? context + first : 1000 + 37 * b;
            for (int j = 0; j < width; ++j)
                positions[b * width + j] = row_first + std::min(j, counts[b] - 1);
        }
        const auto q_bits = to_bf16_bits(host.q), k_bits = to_bf16_bits(host.k),
                   v_bits = to_bf16_bits(host.v);
        GuardedDeviceBuffer dq(q_bits.size() * 2), dk(k_bits.size() * 2), dv(v_bits.size() * 2),
            dp(columns * 4), dvalid(batch * 4), dlanes(batch * 4), dout(q_bits.size() * 2);
        dq.copy_from_host(q_bits.data(), q_bits.size() * 2);
        dk.copy_from_host(k_bits.data(), k_bits.size() * 2);
        dv.copy_from_host(v_bits.data(), v_bits.size() * 2);
        dp.copy_from_host(positions.data(), positions.size() * 4);
        dvalid.copy_from_host(counts.data(), batch * 4);
        dlanes.copy_from_host(lanes.data(), batch * 4);
        Tensor tq(dq.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, batch});
        Tensor tk(dk.data(), DType::BF16, {kHeadDim, geometry.kv_heads, width, batch}),
            tv(dv.data(), DType::BF16, {kHeadDim, geometry.kv_heads, width, batch});
        Tensor tp(dp.data(), DType::I32, {width, batch}),
            tvalid(dvalid.data(), DType::I32, {batch}), tlanes(dlanes.data(), DType::I32, {batch});
        Tensor tout(dout.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, batch});
        const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
            op_geometry(geometry), storage, envelope, batch, width, width, execution);
        GuardedDeviceBuffer scratch(
            std::max<std::size_t>(shape.scratch > 0 ? shape.scratch : capacity, 256));
        WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
        ops::causal_softmax_attention(tq, tk, tv, tp, tvalid, tlanes, op_geometry(geometry),
                                      kAttentionScale, cache.view(), envelope, workspace, tout,
                                      execution);
        cuda_synchronize(device.stream);
        const auto output = copy_from_guarded<std::uint16_t>(dout, q_bits.size());
        return std::vector<std::uint16_t>(
            output.begin(), output.begin() + static_cast<std::ptrdiff_t>(valid * q_column));
    };
    if (shape.prefix > 0) (void)call(0, shape.prefix, 1, shape.prefix);
    return call(shape.prefix, shape.width, shape.batch, shape.valid);
}

// One request's attention over a cache that already holds its keys (the cached entry, as an MTP
// prefill reads it): `width` columns from position `context` over a KV row of `row_keys` keys
// (ShapedCall::row_keys). The BF16 bits.
std::vector<std::uint16_t> shaped_cached_output(const Geometry& geometry, KvCacheStorage storage,
                                                int context, int width, ShapedCaches& caches,
                                                int row_keys = 0, bool shift_q = false) {
    const int visible    = shaped_cache_keys(context);
    const int table_keys = std::max(visible, row_keys);
    const ops::CausalAttentionExecutionEnvelope envelope{1U, std::uint32_t(table_keys)};
    DeviceCache cache(caches.rows(1).front(), MappingPattern::Identity, table_keys);
    auto q_bits     = to_bf16_bits(shaped_columns(geometry, 0, width, 1).q);
    const auto size = q_bits.size();
    if (shift_q) q_bits.insert(q_bits.begin(), 0x7fc1U);
    std::vector<std::int32_t> positions(width);
    for (int j = 0; j < width; ++j) positions[j] = context + j;
    GuardedDeviceBuffer dq(q_bits.size() * 2), dp(positions.size() * 4), dout(size * 2);
    dq.copy_from_host(q_bits.data(), q_bits.size() * 2);
    dp.copy_from_host(positions.data(), positions.size() * 4);
    Tensor tq(static_cast<std::uint16_t*>(dq.data()) + int(shift_q), DType::BF16,
              {kHeadDim, geometry.q_heads, width});
    Tensor tp(dp.data(), DType::I32, {width});
    Tensor tout(dout.data(), DType::BF16, {kHeadDim, geometry.q_heads, width});
    const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
        op_geometry(geometry), storage, envelope, 1, width, width, DeviceContext().execution_view());
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    DeviceContext device;
    ops::causal_softmax_attention_cached(tq, tp, op_geometry(geometry), kAttentionScale,
                                         cache.view(), envelope, workspace, tout,
                                  device.execution_view());
    cuda_synchronize(device.stream);
    return copy_from_guarded<std::uint16_t>(dout, size);
}

// The first columns of `wide` that `narrow` holds must match it bit for bit.
int verify_shape_prefix(const std::string& label, const std::vector<std::uint16_t>& narrow,
                        const std::vector<std::uint16_t>& wide, std::size_t offset = 0) {
    return verify_exact(
        label.c_str(), narrow,
        std::vector<std::uint16_t>(wide.begin() + std::ptrdiff_t(offset),
                                   wide.begin() + std::ptrdiff_t(offset + narrow.size())));
}

// Under the invariant route profile (--activations exact) a request's attention does not follow
// the call's shape: its verify width (which follows the load under speculation), the batch rows
// beside it, a decode step of one column, a prefill call of any width or cut, or the cached entry
// (Qwen3.8 IQ3 greedy alone and beside another request parted under exact with speculation
// before the splits were aligned to the key positions), nor the KV row a session sized from free
// memory: its splits follow its own position. The contexts put the calls on both sides of the
// 32768- and 65536-key shift boundaries (calls from 32767 and 65500 straddle them, so their rows
// close finer splits inside a CTA) and past them (40000, 70000 keys).
int run_shape_invariance_cases(KvCacheStorage storage) {
    const ops::ScopedInvariantRoutes invariant;
    int failures = 0;
    for (const auto& geometry : {kGeometries[0], kGeometries[1]})
        for (const int context : {300, 2900, 12000, 32767, 40000, 65500, 70000}) {
            const std::size_t q_column = std::size_t(kHeadDim) * geometry.q_heads;
            const std::string name     = std::string("shape invariance ") + geometry.name + " " +
                                     cache_name(storage) + " ctx=" + std::to_string(context) + " ";
            ShapedCaches caches(geometry, storage, context);
            const auto output = [&](ShapedCall shape) {
                return shaped_request_output(geometry, storage, context, shape, caches);
            };
            const auto alone = output({});
            const auto wide  = output({.width = 300, .valid = 300});
            failures +=
                verify_shape_prefix(name + "W=1 vs W=4", output({.width = 1, .valid = 1}), alone);
            failures += verify_shape_prefix(name + "W=4 vs W=300", alone, wide);
            failures += verify_shape_prefix(name + "W=130 vs W=300",
                                            output({.width = 130, .valid = 130}), wide);
            // Masked past a chunk's middle: the valid columns of a wider call.
            failures += verify_shape_prefix(name + "W=300 valid 150 vs W=300",
                                            output({.width = 300, .valid = 150}), wide);
            // A prompt cut: 291 columns appended by one call, the next 9 by another.
            failures += verify_shape_prefix(name + "cut at 291 vs W=300",
                                            output({.width = 9, .valid = 9, .prefix = 291}), wide,
                                            291 * q_column);
            for (const auto [width, batch] : {std::pair{8, 1}, std::pair{4, 2}, std::pair{8, 2},
                                              std::pair{16, 1}, std::pair{8, 8}}) {
                // Eight rows past 40K keys take gigabytes of host fixtures; two cover the batch.
                if (batch > 2 && context > 40000) continue;
                failures += verify_shape_prefix(
                    name + "W=4 B=1 vs W=" + std::to_string(width) + " B=" + std::to_string(batch),
                    output({.width = width, .batch = batch, .valid = 4}), alone);
            }
            const auto cached = shaped_cached_output(geometry, storage, context, 300, caches);
            for (const int width : {1, 4, 130})
                failures += verify_shape_prefix(
                    name + "cached W=" + std::to_string(width) + " vs W=300",
                    shaped_cached_output(geometry, storage, context, width, caches), cached);
            // The KV row (block-table width and envelope) a session sizes from free memory: rows of
            // 4K, 32K, 64K and 256K keys give the bytes of the cache's own row. The 32K row is the
            // control (its splits were 512 keys before and are now up to 32K keys); the splits
            // once followed the row, so a 4K row split every 64 keys, a 64K row every 1024 and a
            // 256K row every 4096.
            for (const int row_keys : {4096, 32768, 65536, 262144}) {
                const std::string row = name + "row " + std::to_string(row_keys) + " keys ";
                failures += verify_shape_prefix(
                    row + "W=1 vs W=4", output({.width = 1, .valid = 1, .row_keys = row_keys}),
                    alone);
                failures += verify_shape_prefix(
                    row + "W=300 vs W=300",
                    output({.width = 300, .valid = 300, .row_keys = row_keys}), wide);
                // Eight rows of a 40K cache take gigabytes of host fixtures; 12K covers the batch.
                if (context <= 12000)
                    failures += verify_shape_prefix(
                        row + "W=8 B=8 vs W=4 B=1",
                        output({.width = 8, .batch = 8, .valid = 4, .row_keys = row_keys}), alone);
                for (const int width : {1, 300})
                    failures += verify_shape_prefix(
                        row + "cached W=" + std::to_string(width) + " vs W=300",
                        shaped_cached_output(geometry, storage, context, width, caches, row_keys),
                        cached);
            }
        }
    return failures;
}

// Where ops::prefill_attention_ignores_width says so, a prefill's token has one set of bytes
// whatever the call that computes it: the last call of a prompt can hold 1 to 16 of its tokens, a
// turn of a conversation a few hundred, and the KV row they are appended to follows free memory.
int run_prefill_shape_cases(KvCacheStorage storage) {
    if (!ops::prefill_attention_ignores_width(storage, NINFERNO_BUILD_ARCH)) return 0;
    const ops::ScopedPrefillRoutes prefill;
    int failures = 0;
    for (const auto& geometry : {kGeometries[0], kGeometries[1]})
        for (const int context : {0, 300, 2900, 12000, 40000}) {
            const std::size_t q_column = std::size_t(kHeadDim) * geometry.q_heads;
            const std::string name     = std::string("prefill shape ") + geometry.name + " " +
                                     cache_name(storage) + " ctx=" + std::to_string(context) + " ";
            ShapedCaches caches(geometry, storage, context);
            const auto output = [&](ShapedCall shape) {
                return shaped_request_output(geometry, storage, context, shape, caches);
            };
            const auto wide   = output({.width = 1024, .valid = 1024});
            const auto cached = shaped_cached_output(geometry, storage, context, 1024, caches);
            if (storage == KvCacheStorage::Int8Group64) {
                // Seventeen tokens leave an incomplete row group. A contiguous BF16
                // query need not start on the 16-byte boundary used by packet loads.
                failures += verify_shape_prefix(
                    name + "cached displaced Q",
                    shaped_cached_output(geometry, storage, context, 17, caches, 0, true), cached);
            }
            for (const int width : {1, 3, 8, 16, 17, 64, 130, 256, 300, 512}) {
                const std::string call = "W=" + std::to_string(width) + " vs W=1024";
                failures += verify_shape_prefix(name + call,
                                                output({.width = width, .valid = width}), wide);
                failures += verify_shape_prefix(
                    name + "cached " + call,
                    shaped_cached_output(geometry, storage, context, width, caches), cached);
            }
            for (const int prefix : {44, 291})
                failures += verify_shape_prefix(
                    name + "cut at " + std::to_string(prefix) + " vs W=1024",
                    output({.width = 300 - prefix, .valid = 300 - prefix, .prefix = prefix}), wide,
                    prefix * q_column);
            for (const int row_keys : {65536, 262144})
                for (const int width : {1, 300})
                    failures += verify_shape_prefix(
                        name + "row " + std::to_string(row_keys) +
                            " keys W=" + std::to_string(width) + " vs W=1024",
                        output({.width = width, .valid = width, .row_keys = row_keys}), wide);
        }
    return failures;
}

// `tokens` tokens of a prompt from its `start` on, read one call after another: each appends its
// keys to the cache that the next one reads.
class PromptCalls {
public:
    // Column `loud`, where there is one, has the values 3000 times as large.
    PromptCalls(const Geometry& geometry, KvCacheStorage storage, int start, int tokens,
                int loud = -1)
        : geometry_(geometry), storage_(storage), tokens_(tokens),
          keys_(shaped_cache_keys(start + tokens)), caches_(geometry, storage, start + tokens) {
        auto host = shaped_columns(geometry, 0, tokens, 1);
        if (loud >= 0)
            for (std::size_t i = 0; i < kv_column(); ++i) host.v[loud * kv_column() + i] *= 3000.f;
        const auto upload = [](GuardedDeviceBuffer& to, const auto& values) {
            to.copy_from_host(values.data(), values.size() * sizeof(values[0]));
        };
        std::vector<std::int32_t> positions(tokens);
        std::iota(positions.begin(), positions.end(), start);
        upload(q_, to_bf16_bits(host.q));
        upload(k_, to_bf16_bits(host.k));
        upload(v_, to_bf16_bits(host.v));
        upload(positions_, positions);
        upload(lane_, std::vector<std::int32_t>{0});
    }

    // The outputs' BF16 bits where the first call has `first` tokens and the others `width`.
    std::vector<std::uint16_t> read(int first, int width) {
        const ops::CausalAttentionExecutionEnvelope envelope{1U, std::uint32_t(keys_)};
        const auto execution = device_.execution_view();
        GuardedDeviceBuffer out(q_column() * tokens_ * 2),
            scratch(std::max<std::size_t>(ops::causal_softmax_attention_workspace_capacity_bytes(
                                              op_geometry(geometry_), storage_, envelope, 1, 1,
                                              std::max(first, width), execution),
                                          256));
        BatchDeviceCache cache(caches_.rows(1), MappingPattern::Identity, keys_);
        for (int at = 0, count = first; at < tokens_; at += count) {
            if (at > 0) count = std::min(width, tokens_ - at);
            const std::int32_t valid = count;
            valid_.copy_from_host(&valid, 4);
            const auto columns = [&](GuardedDeviceBuffer& of, std::size_t elements, int heads) {
                return Tensor(static_cast<std::uint16_t*>(of.data()) + elements * at, DType::BF16,
                              {kHeadDim, heads, count, 1});
            };
            Tensor tq = columns(q_, q_column(), geometry_.q_heads),
                   tk = columns(k_, kv_column(), geometry_.kv_heads),
                   tv = columns(v_, kv_column(), geometry_.kv_heads),
                   to = columns(out, q_column(), geometry_.q_heads);
            Tensor tp(static_cast<std::int32_t*>(positions_.data()) + at, DType::I32, {count, 1}),
                tvalid(valid_.data(), DType::I32, {1}), tlane(lane_.data(), DType::I32, {1});
            WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
            ops::causal_softmax_attention(tq, tk, tv, tp, tvalid, tlane, op_geometry(geometry_),
                                          kAttentionScale, cache.view(), envelope, workspace, to,
                                          execution);
            cuda_synchronize(device_.stream);
        }
        return copy_from_guarded<std::uint16_t>(out, q_column() * tokens_);
    }

    [[nodiscard]] std::size_t q_column() const { return std::size_t(kHeadDim) * geometry_.q_heads; }

private:
    [[nodiscard]] std::size_t kv_column() const {
        return std::size_t(kHeadDim) * geometry_.kv_heads;
    }

    const Geometry& geometry_;
    KvCacheStorage storage_;
    int tokens_, keys_;
    ShapedCaches caches_;
    DeviceContext device_;
    GuardedDeviceBuffer q_{q_column() * tokens_ * 2}, k_{kv_column() * tokens_ * 2},
        v_{kv_column() * tokens_ * 2}, positions_{std::size_t(tokens_) * 4}, valid_{4}, lane_{4};
};

// An INT8 tile of 64 keys sums in FP16, and where a value is past 1016 it divides all its scales
// first (settle_scales). The key behind a cut can be such a one: then the tokens before it in its
// tile are not divided in a call that ends at the cut, and the smallest of their sums round
// otherwise. No other token's bytes differ, and theirs by the last place.
int run_prompt_loud_value_case() {
    constexpr int kCut = 1000, kTile = kCut / 64 * 64;
    PromptCalls calls(kGeometries[3], KvCacheStorage::Int8Group64, 0, 1536, kCut);
    const auto whole = calls.read(1024, 1024), cut = calls.read(kCut, 1024);
    int failures = 0;
    for (std::size_t i = 0; i < whole.size(); ++i) {
        const int token = static_cast<int>(i / calls.q_column());
        const float a = bf16_to_f32(whole[i]), b = bf16_to_f32(cut[i]);
        const bool near = token >= kTile && token < kCut &&
                          std::abs(a - b) <= std::max(std::abs(a), std::abs(b)) / 100 + 1e-4f;
        if (whole[i] == cut[i] || near) continue;
        if (++failures == 1)
            std::cout << "prompt calls INT8, a value of 3000 behind the cut: token " << token
                      << " has " << b << ", not " << a << "\n";
    }
    return failures > 0 ? 1 : 0;
}

// A prompt read by calls of one width, and by calls of 1024 after a first one that a cut leaves
// short, is the same bytes: 4096 tokens from its start, and 2048 past the key where the blocks
// become twice as long.
int run_prompt_call_cases(KvCacheStorage storage) {
    if (!ops::prefill_attention_ignores_width(storage, NINFERNO_BUILD_ARCH)) return 0;
    const ops::ScopedPrefillRoutes prefill;
    const Geometry& geometry = kGeometries[3];
    int failures             = 0;
    for (const auto& [start, tokens] : {std::pair{0, 4096}, {7000, 2048}}) {
        PromptCalls calls(geometry, storage, start, tokens);
        const auto whole = calls.read(1024, 1024);
        for (const auto& [first, width] : {std::pair{1, 1},
                                           {17, 17},
                                           {64, 64},
                                           {1000, 1000},
                                           {1, 1024},
                                           {7, 1024},
                                           {50, 1024},
                                           {1000, 1024}}) {
            const std::string label = std::string("prompt calls ") + cache_name(storage) + " " +
                                      geometry.name + " from " + std::to_string(start) + ": " +
                                      std::to_string(first) + ", then " + std::to_string(width) +
                                      " a call vs 1024";
            failures += verify_exact(label.c_str(), calls.read(first, width), whole);
        }
    }
    return failures + (storage == KvCacheStorage::Int8Group64 ? run_prompt_loud_value_case() : 0);
}

// The prompt kernel takes a call's first tokens over their key blocks in turn and the others with
// theirs side by side, all at once or a few at a time, by the time of each and by the workspace
// (prompt/schedule.h causal_prompt_schedule): one set of bytes. Of each kind of schedule run the
// narrowest and the widest call that takes it, with room for a turn's state, a third or all of the
// blocks' partials. The Op is told of 30 SMs on every card, so that they are the same calls.
int run_prompt_schedule_cases(KvCacheStorage storage) {
    if (!ops::prefill_attention_ignores_width(storage, NINFERNO_BUILD_ARCH)) return 0;
    constexpr int kMultiprocessors = 30;
    const ops::ScopedPrefillRoutes prefill;
    const auto ctas = ops::causal_prompt_ctas(storage);

    struct Call {
        int width           = 0;
        std::size_t scratch = 0;
        ops::CausalPromptSchedule schedule{};
    };

    const std::array<const char*, 6> kinds{"in turn",
                                           "at once",
                                           "in parts",
                                           "both ways",
                                           "in turn, half CTAs",
                                           "at once, SMs to spare"};
    int failures = 0;
    for (const auto& geometry : kGeometries) {
        // A complete short panel versus the same row split between
        // launches. Keep the final block partial and some tokens idle.
        {
            constexpr int context = 1300, width = 9;
            ShapedCaches caches(geometry, storage, context);
            const int count =
                ops::kCausalPromptCuts.count(shaped_cache_keys(context), geometry.kv_heads);
            const auto call = [&](int held) {
                return shaped_request_output(
                    geometry, storage, context,
                    {.width   = width,
                     .valid   = 6,
                     .scratch = ops::causal_prompt_partial_bytes(geometry.q_heads, width, held),
                     .multiprocessors = 96},
                    caches);
            };
            failures += verify_shape_prefix("short complete prompt panel", call(count), call(2));
        }
        for (const int context : {2900, 12000, 40000}) {
            const std::string name = std::string("prompt schedule ") + cache_name(storage) + " " +
                                     geometry.name + " ctx=" + std::to_string(context) + ": ";
            const int keys   = shaped_cache_keys(context);
            const int blocks = ops::kCausalPromptCuts.count(keys, geometry.kv_heads);
            std::array<Call, kinds.size()> narrowest, widest;
            for (int width = 1; width <= 1000; ++width) {
                const auto partials = [&](int count) {
                    return ops::causal_prompt_partial_bytes(geometry.q_heads, width, count);
                };
                for (const std::size_t scratch :
                     {ops::causal_prompt_state_bytes(geometry.q_heads, width),
                      partials(blocks / 3 + 1), partials(blocks)}) {
                    const auto run =
                        ops::causal_prompt_schedule(ctas, geometry.q_heads, geometry.kv_heads,
                                                    width, keys, kMultiprocessors, scratch);
                    if (run.swept == 0 && run.at_once == 0) continue; // no room
                    const std::array<bool, kinds.size()> of_kind{
                        run.swept == width,
                        run.swept == 0 && run.at_once == blocks,
                        run.at_once > 0 && run.at_once < blocks,
                        run.swept > 0 && run.swept < width,
                        run.half_slots > 1,
                        run.at_once > 0 && ops::causal_prompt_few(
                                               ctas, geometry.q_heads, geometry.kv_heads,
                                               width - run.swept, run.at_once, kMultiprocessors)};
                    for (std::size_t kind = 0; kind < kinds.size(); ++kind) {
                        if (!of_kind[kind]) continue;
                        widest[kind] = {width, scratch, run};
                        if (narrowest[kind].width == 0) narrowest[kind] = widest[kind];
                    }
                }
            }
            ShapedCaches caches(geometry, storage, context);
            const auto wide = shaped_request_output(geometry, storage, context,
                                                    {.width = 1024, .valid = 1024}, caches);
            // The paired prompt path needs one SM per 32-row CTA. Cross
            // that boundary without changing the query or the key cuts.
            if (context == 2900 &&
                (storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Fp8E4M3Row256)) {
                for (int width : {17, 64}) {
                    const int rows = geometry.q_heads / geometry.kv_heads * width;
                    const int wave = (rows + 31) / 32 * geometry.kv_heads * blocks;
                    for (int sms : {wave - 1, wave}) {
                        failures += verify_shape_prefix(
                            name + "paired W=" + std::to_string(width) +
                                " SM=" + std::to_string(sms),
                            shaped_request_output(geometry, storage, context,
                                                  {.width   = width,
                                                   .valid   = width,
                                                   .scratch = ops::causal_prompt_partial_bytes(
                                                       geometry.q_heads, width, blocks),
                                                   .multiprocessors = sms},
                                                  caches),
                            wide);
                    }
                }
            }
            if (storage == KvCacheStorage::Fp8KeyNvfp4Value && context == 2900) {
                // A short continued turn on either side of one CTA per SM.
                // Keep the key cuts and workspace fixed.
                constexpr int width = 17;
                const int groups    = geometry.q_heads / geometry.kv_heads;
                const int wave      = ((groups * width + 31) / 32) * geometry.kv_heads * blocks;
                for (int sms : {wave - 1, wave}) {
                    failures += verify_shape_prefix(
                        name + "short turn on " + std::to_string(sms) + " SMs",
                        shaped_request_output(geometry, storage, context,
                                              {.width   = width,
                                               .valid   = width,
                                               .scratch = ops::causal_prompt_partial_bytes(
                                                   geometry.q_heads, width, blocks),
                                               .multiprocessors = sms},
                                              caches),
                        wide);
                }
            }
            if (blocks >= 16) {
                const int limit = 256 / geometry.q_heads;
                for (int width : {limit, limit + 1}) {
                    failures += verify_shape_prefix(
                        name + "prompt merge boundary W=" + std::to_string(width),
                        shaped_request_output(geometry, storage, context,
                                              {.width   = width,
                                               .valid   = width,
                                               .scratch = ops::causal_prompt_partial_bytes(
                                                   geometry.q_heads, width, blocks),
                                               .multiprocessors = kMultiprocessors},
                                              caches),
                        wide);
                }
            }
            for (std::size_t kind = 0; kind < kinds.size(); ++kind) {
                // Half-height CTAs only end a wave that full ones would leave idle, and the last
                // kind is a codec's with few_rows, over few blocks.
                if (widest[kind].width == 0 && kind < 4) {
                    std::cerr << name << "no call runs " << kinds[kind] << "\n";
                    ++failures;
                }
                for (const Call& call : {narrowest[kind], widest[kind]}) {
                    if (call.width == 0) continue;
                    failures += verify_shape_prefix(
                        name + kinds[kind] + ", W=" + std::to_string(call.width) + ", swept " +
                            std::to_string(call.schedule.swept) + ", blocks " +
                            std::to_string(call.schedule.at_once) + " of " + std::to_string(blocks),
                        shaped_request_output(geometry, storage, context,
                                              {.width           = call.width,
                                               .valid           = call.width,
                                               .scratch         = call.scratch,
                                               .multiprocessors = kMultiprocessors},
                                              caches),
                        wide);
                }
            }
        }
    }
    return failures;
}

int run_storage_cases(DeviceExecutionView execution, KvCacheStorage storage) {
    int failures = verify_workspace_capacity_contract(execution, storage);
    {
        // The invariant route profile's partitions and chunked launches size their own partials.
        const ops::ScopedInvariantRoutes invariant;
        failures += verify_workspace_capacity_contract(execution, storage);
    }
    {
        const ops::ScopedPrefillRoutes prefill;
        failures += verify_workspace_capacity_contract(execution, storage);
    }
    if (storage == KvCacheStorage::Nvfp4Group16) {
        failures += run_nvfp4_cases(execution);
        failures += run_nvfp4_slab_cases(execution);
        failures += run_quantized_batch_cases(execution, storage, 720u);
        failures += report_quantization_quality(storage, 724u);
    } else if (storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        failures += run_k8v4_cases(execution);
        failures += run_quantized_batch_cases(execution, storage, 815u);
        failures += report_quantization_quality(storage, 819u);
    }
    if (storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Int8Group64)
        for (const auto& geometry : kGeometries)
            failures += run_geometry(execution, geometry, storage);
    if (storage != KvCacheStorage::BFloat16) {
        failures += run_quantized_causal_cases(execution, storage);
    } else {
        // Complete cache tiles, a mixed append tile, and a page tail.
        for (const auto& g : kGeometries) {
            failures +=
                run_a1_case(execution, g, storage, {3, 127, 192, 751u}, MappingPattern::Fragmented);
            failures +=
                run_a3_case(execution, g, storage, {4, 126, 192, 752u}, MappingPattern::Offset);
        }
        const std::array<int, 7> queries{0, 63, 64, 127, 128, 511, 1023};
        for (const auto& geometry : kGeometries)
            failures += run_a1_case(execution, geometry, storage, {1024, 8192, 9216, 951u},
                                    MappingPattern::Fragmented, queries);
        failures += run_a3_case(execution, kGeometries[1], storage, {1024, 8192, 9216, 952u},
                                MappingPattern::Fragmented, queries);
        failures += run_a3_case(execution, kGeometries[0], storage, {1, 131072, 262144, 953u},
                                MappingPattern::Fragmented);
    }
    failures += run_batch_cases(execution, storage);
    failures += run_graph_envelope_cases(execution, storage);
    if (storage == KvCacheStorage::BFloat16) {
        failures += verify_bf16_partition_capacity();
        failures += verify_aligned_position_partition();
    }
    failures += run_verify_width_cases(execution, storage);
    failures += run_side_cases(execution, storage);
    failures += run_numerical_profile_cases(execution, storage);
    // The INT8 prompt kernel runs its last wave as 64-row CTAs by SM count (an RTX 3090's 82 SMs
    // split four slots of a 1024-wide h24 call): these counts reach that layout on any card.
    if (storage == KvCacheStorage::Int8Group64)
        for (const int sms : {82, 30})
            failures += run_numerical_profile_cases({execution.stream, sms}, storage);
    failures += run_small_prefill_cases(execution, storage);
    failures += run_shape_invariance_cases(storage);
    failures += run_prefill_shape_cases(storage);
    failures += run_prompt_call_cases(storage);
    failures += run_prompt_schedule_cases(storage);
    return failures;
}

// A masked verify whose padding columns keep positions past the last valid column: the MTP
// alignment pass passes the verify positions (clamped at the draft extent) with only the accepted
// columns valid. Every pool byte from a row's first unwritten position on is poisoned with 0xFF,
// which is NaN in each codec's scale or code plane. The output must stay finite and equal, byte
// for byte, to the same call over a clean finite pool; the clean call must match the oracle.
struct UnwrittenCase {
    std::int32_t width;
    std::vector<std::int32_t> contexts;
    std::vector<std::int32_t> valid_columns;
    std::vector<std::int32_t> extents;
    std::uint32_t seed;
    // Nonzero: a graph-style envelope reaching this many keys. Short windows then take the
    // small-T route (not the prompt route) and the device splits them into few-key splits, so
    // whole splits lie past the last valid key.
    std::uint32_t loose_envelope = 0;
};

int run_unwritten_poison_case(const Geometry& geometry, KvCacheStorage storage,
                              const UnwrittenCase& test_case) {
    const int batch = static_cast<int>(test_case.contexts.size()), width = test_case.width;
    int maximum_visible = 1;
    for (int b = 0; b < batch; ++b)
        maximum_visible =
            std::max(maximum_visible, test_case.contexts[b] + test_case.extents[b] + 1);
    const ops::CausalAttentionExecutionEnvelope envelope{
        static_cast<unsigned>(maximum_visible),
        std::max(static_cast<unsigned>(maximum_visible), test_case.loose_envelope)};
    const std::size_t q_column_elements  = std::size_t(kHeadDim) * geometry.q_heads,
                      kv_column_elements = std::size_t(kHeadDim) * geometry.kv_heads;
    const std::size_t columns            = std::size_t(width) * batch;
    auto q = make_bf16_values(q_column_elements * columns, test_case.seed, -.25f, .25f);
    auto k = make_bf16_values(kv_column_elements * columns, test_case.seed + 1u, -.25f, .25f);
    auto v = make_bf16_values(kv_column_elements * columns, test_case.seed + 2u, -1.f, 1.f);
    inject_codec_edges(geometry, columns, k, v);
    std::vector<HostCache> initial;
    std::vector<std::int32_t> lanes(batch);
    for (int row = 0; row < batch; ++row) {
        initial.push_back(
            make_cache(geometry, storage,
                       std::max<int>(maximum_visible + 3, test_case.loose_envelope),
                       test_case.seed + 20u + 3u * row));
        lanes[row] = batch - 1 - row;
    }
    std::vector<std::int32_t> positions(columns);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < width; ++j)
            positions[b * width + j] = test_case.contexts[b] + std::min(j, test_case.extents[b]);

    const auto q_bits = to_bf16_bits(q), k_bits = to_bf16_bits(k), v_bits = to_bf16_bits(v);
    GuardedDeviceBuffer dq(q.size() * 2), dk(k.size() * 2), dv(v.size() * 2), dp(columns * 4),
        dvalid(batch * 4), dlanes(batch * 4), dout(q.size() * 2);
    dq.copy_from_host(q_bits.data(), q_bits.size() * 2);
    dk.copy_from_host(k_bits.data(), k_bits.size() * 2);
    dv.copy_from_host(v_bits.data(), v_bits.size() * 2);
    dp.copy_from_host(positions.data(), positions.size() * 4);
    dvalid.copy_from_host(test_case.valid_columns.data(), batch * 4);
    dlanes.copy_from_host(lanes.data(), batch * 4);
    Tensor tq(dq.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, batch});
    Tensor tk(dk.data(), DType::BF16, {kHeadDim, geometry.kv_heads, width, batch}),
        tv(dv.data(), DType::BF16, {kHeadDim, geometry.kv_heads, width, batch});
    Tensor tp(dp.data(), DType::I32, {width, batch}), tvalid(dvalid.data(), DType::I32, {batch}),
        tlanes(dlanes.data(), DType::I32, {batch});
    Tensor tout(dout.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, batch});
    const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
        op_geometry(geometry), storage, envelope, batch, width, width, DeviceContext().execution_view());
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
    DeviceContext device;

    const auto run = [&](bool poisoned) {
        BatchDeviceCache cache(initial, MappingPattern::Fragmented,
                               static_cast<std::int32_t>(envelope.max_visible_keys));
        if (poisoned)
            for (int b = 0; b < batch; ++b)
                cache.poison_from(lanes[b], test_case.contexts[b] + test_case.valid_columns[b],
                                  0xff);
        WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
        dout.fill(0xff);
        scratch.fill(poisoned ? 0xa5 : 0x5a);
        cuda_synchronize();
        ops::causal_softmax_attention(tq, tk, tv, tp, tvalid, tlanes, op_geometry(geometry),
                                      kAttentionScale, cache.view(), envelope, workspace, tout,
                                      device.execution_view());
        cuda_synchronize(device.stream);
        return copy_from_guarded<std::uint16_t>(dout, q.size());
    };
    const auto clean    = run(false);
    const auto poisoned = run(true);

    std::string label = std::string("unwritten poison ") + geometry.name + " " +
                        cache_name(storage) + " W=" + std::to_string(width) +
                        " B=" + std::to_string(batch) +
                        (test_case.loose_envelope ? " loose-envelope" : "") + " ctx=" +
                        std::to_string(test_case.contexts[0]) + " valid/extent+1=";
    for (int b = 0; b < batch; ++b)
        label += std::to_string(test_case.valid_columns[b]) + "/" +
                 std::to_string(test_case.extents[b] + 1) + (b + 1 < batch ? "," : "");
    int failures = 0;
    std::size_t non_finite = 0, differing = 0;
    for (std::size_t i = 0; i < poisoned.size(); ++i) {
        if ((poisoned[i] & 0x7f80u) == 0x7f80u) ++non_finite;
        if (poisoned[i] != clean[i]) ++differing;
    }
    if (non_finite != 0 || differing != 0) {
        std::cerr << label << ": poisoned pool leaked into the output (" << non_finite
                  << " non-finite, " << differing << " of " << poisoned.size()
                  << " BF16 values differ from the clean pool)\n";
        ++failures;
    }

    auto expected = initial;
    std::vector<double> reference(q.size(), 0.0);
    for (int b = 0; b < batch; ++b) {
        const int valid = test_case.valid_columns[b];
        if (valid == 0) continue;
        const std::vector<int> row_positions(positions.begin() + b * width,
                                             positions.begin() + b * width + valid);
        auto row_q = extract_request_columns(q, q_column_elements, width, b, valid);
        auto row_k = extract_request_columns(k, kv_column_elements, width, b, valid);
        auto row_v = extract_request_columns(v, kv_column_elements, width, b, valid);
        append_cache(expected[lanes[b]], row_k, row_v, row_positions);
        insert_request_columns(ideal_attention(row_q, expected[lanes[b]], row_positions),
                               q_column_elements, width, b, reference);
    }
    failures += verify_attention(label + " clean", bf16_bits_to_double(clean), reference,
                                 attention_criterion(storage));
    failures += verify_invalid_columns_zero(label, poisoned, geometry, width,
                                            test_case.valid_columns);
    failures += dout.verify_guards(label) + scratch.verify_guards(label);
    return failures;
}

// A V value past 127 x 65504 makes its INT8 group's FP16 scale infinite. The INT8 prompt
// kernel's partial rescale searched for a shift that brings the scale under its limit and never
// found one: the call never returned and the GPU stayed busy (iamwavecut/ninfer-all#137, fixed in
// int8/prompt_codec.cuh by kPartialMaxShift). The call must return, and the columns
// before the 64-key tile holding the outsized value must stay finite and match the same call
// without it. Columns from that tile's first key on share its FP16 partial shift, which follows
// the largest V scale of the whole tile (keys masked for the column included), so their values
// move by the shift's rounding. The case reaches the INT8 prompt kernel on builds of sm_80 and
// later; elsewhere it only checks the path of theirs.
int run_infinite_v_scale_case(const Geometry& geometry) {
    constexpr KvCacheStorage storage = KvCacheStorage::Int8Group64;
    constexpr int width = 1024, outsized = 300;
    const ops::CausalAttentionExecutionEnvelope envelope{width, width};
    const std::size_t q_column_elements  = std::size_t(kHeadDim) * geometry.q_heads,
                      kv_column_elements = std::size_t(kHeadDim) * geometry.kv_heads;
    auto q = make_bf16_values(q_column_elements * width, 4100u, -.25f, .25f);
    auto k = make_bf16_values(kv_column_elements * width, 4101u, -.25f, .25f);
    auto v = make_bf16_values(kv_column_elements * width, 4102u, -1.f, 1.f);
    std::vector<HostCache> initial{make_cache(geometry, storage, width + 3, 4103u)};
    std::vector<std::int32_t> positions(width), lanes{0}, valid{width};
    for (int j = 0; j < width; ++j) positions[j] = j;
    const auto q_bits = to_bf16_bits(q), k_bits = to_bf16_bits(k);
    auto v_clean = to_bf16_bits(v), v_outsized = v_clean;
    v_outsized[std::size_t(outsized) * kv_column_elements] = f32_to_bf16(1.0e7f);
    GuardedDeviceBuffer dq(q.size() * 2), dk(k.size() * 2), dv(v.size() * 2), dp(width * 4),
        dvalid(4), dlanes(4), dout(q.size() * 2);
    dq.copy_from_host(q_bits.data(), q_bits.size() * 2);
    dk.copy_from_host(k_bits.data(), k_bits.size() * 2);
    dp.copy_from_host(positions.data(), positions.size() * 4);
    dvalid.copy_from_host(valid.data(), 4);
    dlanes.copy_from_host(lanes.data(), 4);
    Tensor tq(dq.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, 1});
    Tensor tk(dk.data(), DType::BF16, {kHeadDim, geometry.kv_heads, width, 1}),
        tv(dv.data(), DType::BF16, {kHeadDim, geometry.kv_heads, width, 1});
    Tensor tp(dp.data(), DType::I32, {width, 1}), tvalid(dvalid.data(), DType::I32, {1}),
        tlanes(dlanes.data(), DType::I32, {1});
    Tensor tout(dout.data(), DType::BF16, {kHeadDim, geometry.q_heads, width, 1});
    const auto capacity = ops::causal_softmax_attention_workspace_capacity_bytes(
        op_geometry(geometry), storage, envelope, 1, width, width,
        DeviceContext().execution_view());
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 256));
    DeviceContext device;
    const auto run = [&](const std::vector<std::uint16_t>& v_bits) {
        dv.copy_from_host(v_bits.data(), v_bits.size() * 2);
        BatchDeviceCache cache(initial, MappingPattern::Fragmented,
                               static_cast<std::int32_t>(envelope.max_visible_keys));
        WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
        dout.fill(0xff);
        cuda_synchronize();
        ops::causal_softmax_attention(tq, tk, tv, tp, tvalid, tlanes, op_geometry(geometry),
                                      kAttentionScale, cache.view(), envelope, workspace, tout,
                                      device.execution_view());
        cuda_synchronize(device.stream);
        return copy_from_guarded<std::uint16_t>(dout, q.size());
    };
    const auto clean = run(v_clean);
    const auto large = run(v_outsized);
    const std::string label = std::string("infinite V scale ") + geometry.name;
    int failures            = 0;
    for (std::size_t i = 0; i < std::size_t(outsized / 64 * 64) * q_column_elements; ++i) {
        if ((large[i] & 0x7f80u) == 0x7f80u || large[i] != clean[i]) {
            std::cerr << label << ": a column before the outsized value changed (element " << i
                      << ")\n";
            ++failures;
            break;
        }
    }
    return failures + dout.verify_guards(label) + scratch.verify_guards(label);
}

int run_unwritten_poison_cases() {
    int failures = 0;
    for (auto storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value}) {
        for (const Geometry& geometry : kGeometries) {
            const int max_width = geometry.q_heads == 24 ? 16 : 6;
            for (int width = 2; width <= max_width; ++width) {
                // Solo: every valid count below the width at the widest extent. Context 0 leaves
                // whole splits past the last valid key; 61 and 2045 cross 64-key tiles and pages.
                for (int valid = 1; valid < width; ++valid)
                    for (int context : {0, 61, 2045}) {
                        if (context == 2045 && valid != 1 && valid != width - 1) continue;
                        failures += run_unwritten_poison_case(
                            geometry, storage,
                            {width, {context}, {valid}, {width - 1},
                             static_cast<std::uint32_t>(3100 + 17 * width + valid + context)});
                    }
                // Short window, graph-style envelope: small-T with whole splits past key_end.
                for (int valid = 1; valid < width; ++valid)
                    failures += run_unwritten_poison_case(
                        geometry, storage,
                        {width, {0}, {valid}, {width - 1},
                         static_cast<std::uint32_t>(3500 + 17 * width + valid), 4096u});
                // Batch: mixed valid counts, extents and contexts in one masked launch.
                UnwrittenCase c{width, {}, {}, {}, static_cast<std::uint32_t>(3900 + width)};
                for (int b = 0; b < 4; ++b) {
                    const int valid  = b == 0 ? 1 : b == 1 ? width - 1 : b == 2 ? width : 0;
                    const int extent = b == 2 ? width - 1 : std::max(valid - 1, width - 1 - b);
                    c.contexts.push_back(b == 0 ? 0 : b == 1 ? 63 : b == 2 ? 130 : 17);
                    c.valid_columns.push_back(valid);
                    c.extents.push_back(extent);
                }
                failures += run_unwritten_poison_case(geometry, storage, c);
            }
            // A prompt's call: all of its columns live, and its last key inside a key tile (1 and
            // 63 of 64 keys, or a part), from an empty cache, within a page and across one.
            for (const int width : {17, 65, 127, 300, 513})
                for (const int context : {0, 61, 2045})
                    failures += run_unwritten_poison_case(
                        geometry, storage,
                        {width,
                         {context},
                         {width},
                         {width - 1},
                         static_cast<std::uint32_t>(4300 + 17 * width + context)});
        }
    }
    return failures;
}

} // namespace

int run_softmax_attention_causal_cache_tests(std::optional<KvCacheStorage> selected,
                                             bool prefill_shapes_only) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    DeviceContext device;
    const auto execution = device.execution_view();
    int failures         = 0;
    for (const auto storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value}) {
        if (selected && storage != *selected) continue;
        const auto started = std::chrono::steady_clock::now();
        int current        = prefill_shapes_only ? run_prefill_shape_cases(storage)
                                                 : run_storage_cases(execution, storage);
        if (prefill_shapes_only)
            current += run_prompt_call_cases(storage) + run_prompt_schedule_cases(storage);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::cout << (current ? "FAIL" : "PASS") << " causal_softmax_attention "
                  << cache_name(storage) << " public-contract correctness (" << seconds << " s)"
                  << std::endl;
        failures += current;
    }
    return failures ? 1 : 0;
}

int run_softmax_attention_unwritten_tests() {
    if (cuda_unavailable()) return 77;
    int failures = run_unwritten_poison_cases();
    for (const Geometry& geometry : kGeometries) failures += run_infinite_v_scale_case(geometry);
    std::cout << (failures ? "FAIL" : "PASS") << " causal attention never reads unwritten KV\n";
    return failures ? 1 : 0;
}
