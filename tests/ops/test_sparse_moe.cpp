#include "core/weight.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sparse_moe.h"

#include "ops/nvfp4_activation.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

// SparseMoe is the exact qwen3_6_35b_a3b post-mixer Op. qwen3_6_27b has a dense SwiGLU
// post-mixer and therefore contributes no second SparseMoe geometry.
constexpr std::int32_t kHidden         = 2048;
constexpr std::int32_t kExperts        = 256;
constexpr std::int32_t kTopK           = 8;
constexpr std::int32_t kIntermediate   = 512;
constexpr std::int32_t kExpertGateRows = 2 * kIntermediate;
constexpr std::int32_t kRoutedGateRows = kExperts * kExpertGateRows;
constexpr std::int32_t kRoutedDownRows = kExperts * kHidden;
constexpr std::int32_t kSharedGateRows = 2 * kIntermediate;

// All registered variants consume represented BF16 activations and expose one BF16 destination.
// The bound belongs to that A16 compute profile, not to a codec, T, private route, or schedule.
// The limits retain modest headroom over the measured maxima from the complete case matrix:
// rel-L2 1.117e-2 and pointwise 3.687e-3.
constexpr ReductionCriterion kSparseMoeA16Tolerance{
    /*relative_l2*/ 1.2e-2,
    /*gross_absolute*/ 4.0e-3,
    /*gross_relative_to_max_reference*/ 0.0,
};

// NVFP4 weights decode into exactly the values the oracle is built from, and the activations are
// the oracle's too: represented BF16 below the prefill frontier, their four-bit image from there on
// (kNvfp4QuantizedFrom). So the remaining error is the BF16 rounding of the destination plus the
// FP32 accumulation of the dot product. Both terms are relative: the absolute term above is a
// number from the row-split fixture, whose references peak near 0.3 where these peak near 1154, so
// it bounds a different quantity.
//
// The two terms are bounded differently, and the second is why the gross bound is not the same
// number as the L2 one. Over a whole vector the roundings are independent and average down, which
// is what 2.5e-3 of the reference RMS describes. One element does not average: the accumulation
// can carry the exact value across a rounding boundary, and the destination then lands on the
// wrong side of it.
//
// BF16 keeps eight significand bits, so inside a binade the spacing is 2^(e-7) and the relative
// ulp runs over (2^-8, 2^-7]. Half an ulp is therefore at most 2^-8 of the value - 3.9e-3 - and
// since no element exceeds the maximum reference, 4.0e-3 of that maximum bounds the rounding of
// any one of them. That is the format's number, not this fixture's.
//
// The case that showed the old bound was below it: at T=1 the reference peaks at 665, so 2.5e-3
// set the limit at 1.66, and an element whose exact value is 637.701 lands on 636 - the nearest
// BF16 there, the grid stepping by 4 - for an error of 1.70. The destination was right and the
// bound was not.
//
// Measured: rel-L2 1.72e-3 up to twelve tokens and 2.33e-3 on the prompt route, which rounds every
// expert's output to BF16 as well, against 2.5e-3; the worst element 0.86 against the 0.88 this
// bound allows.
constexpr ReductionCriterion kSparseMoeNvfp4Tolerance{
    /*relative_l2*/ 2.5e-3,
    /*gross_absolute*/ 0.0,
    /*gross_relative_to_max_reference*/ 4.0e-3,
};

// The first width of the NVFP4 prompt route, whose activations are rounded to four bits.
constexpr std::int32_t kNvfp4QuantizedFrom = 13;

// Graph replays of the decode (T=1) and small-T (T=2) routes, whose kernels are chained with
// programmatic dependent launch, each on a NaN-filled workspace.
constexpr int kPdlReplays = 10000;

constexpr std::size_t kOutputGuardBytes = 256;
constexpr std::uint8_t kOutputGuardByte = 0xa5;

struct QuantGeometry {
    std::int32_t group;
    std::size_t code_bytes_per_group;
    std::size_t high_bytes_per_group;
};

QuantGeometry quant_geometry(QType qtype) {
    switch (qtype) {
    case QType::Q4_G64_FP16:
        return {64, 32, 0};
    case QType::Q5_G64_FP16:
        return {64, 32, 8};
    case QType::Q6_G64_FP16:
        return {64, 32, 16};
    case QType::Q8_G32_FP16:
        return {32, 32, 0};
    default:
        throw std::invalid_argument("sparse_moe test: unsupported codec");
    }
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        bits[index] = f32_to_bf16(values[index]);
    }
    return bits;
}

class GuardedBf16Output {
public:
    explicit GuardedBf16Output(std::size_t words)
        : storage_(words * sizeof(std::uint16_t), kOutputGuardBytes, kOutputGuardByte),
          words_(words) {}

    void* data() noexcept { return storage_.data(); }

    const void* data() const noexcept { return storage_.data(); }

    std::vector<double> values() const { return from_device_bf16(data(), words_); }

    int verify_guards(const std::string& label) const { return storage_.verify_guards(label); }

private:
    GuardedDeviceBuffer storage_;
    std::size_t words_;
};

// NVFP4 keeps its two planes in one payload at a fixed geometry -- codes from the start,
// scales at the 256-aligned end of them, and after those one weight divisor for each separately
// quantised matrix stacked into the plane -- so this cannot reuse the two independent buffers a
// row-split weight has.
class DeviceNvfp4 {
public:
    DeviceNvfp4(std::int32_t rows, std::int32_t columns, std::int32_t divisor_rows)
        : rows_(rows), columns_(columns), divisor_rows_(checked_divisor_rows(rows, divisor_rows)),
          code_plane_bytes_(static_cast<std::size_t>(rows) * columns / 2),
          scale_offset_((code_plane_bytes_ + 255) / 256 * 256),
          scale_plane_bytes_(static_cast<std::size_t>(rows) * columns / 16),
          storage_(scale_offset_ + scale_plane_bytes_ +
                   static_cast<std::size_t>(rows / divisor_rows) * sizeof(float)) {
        storage_.fill(0);
    }

    // The member initialiser divides by this, so the check cannot wait for the body.
    static std::int32_t checked_divisor_rows(std::int32_t rows, std::int32_t divisor_rows) {
        if (divisor_rows <= 0 || rows % divisor_rows != 0 || divisor_rows % 128 != 0) {
            throw std::invalid_argument("sparse_moe test: invalid NVFP4 divisor stride");
        }
        return divisor_rows;
    }

    void copy_rows(const quantized_weight::PackedWeight& source, std::int32_t destination_row) {
        const std::int32_t source_rows = source.weight.n;
        if (source.weight.qtype != QType::NVFP4 || source.weight.k != columns_ || source_rows < 1 ||
            (source_rows % 128) != 0 || destination_row < 0 || (destination_row % 128) != 0 ||
            destination_row > rows_ - source_rows) {
            throw std::invalid_argument("sparse_moe test: invalid NVFP4 row copy");
        }
        const std::size_t code_bytes  = static_cast<std::size_t>(source_rows) * columns_ / 2;
        const std::size_t scale_bytes = static_cast<std::size_t>(source_rows) * columns_ / 16;
        storage_.copy_from_host(source.payload.data(), code_bytes,
                                static_cast<std::size_t>(destination_row) * columns_ / 2);
        // A scale tile spans 128 rows, and both the source and the destination row are multiples
        // of that, so the tile index scales with the row exactly.
        storage_.copy_from_host(source.payload.data() + source.scale_plane_offset, scale_bytes,
                                scale_offset_ +
                                    static_cast<std::size_t>(destination_row) * columns_ / 16);
        if (source_rows > divisor_rows_ || destination_row % divisor_rows_ != 0) {
            throw std::invalid_argument("sparse_moe test: a copy may not span two divisors");
        }
        storage_.copy_from_host(source.payload.data() + source.weight_divisor_offset, sizeof(float),
                                scale_offset_ + scale_plane_bytes_ +
                                    static_cast<std::size_t>(destination_row / divisor_rows_) *
                                        sizeof(float));
        if (destination_row == 0) { weight_scale_divisor_ = source.weight.weight_scale_divisor; }
        input_scale_divisor_ = source.weight.input_scale_divisor;
    }

    Weight weight() const {
        Weight result{};
        result.payload              = storage_.p;
        result.payload_bytes        = storage_.bytes;
        result.high_plane_bytes     = 0;
        result.qtype                = QType::NVFP4;
        result.group_size           = 16;
        result.qdata                = storage_.p;
        result.qhigh                = nullptr;
        result.scales               = static_cast<std::uint8_t*>(storage_.p) + scale_offset_;
        result.n                    = rows_;
        result.k                    = columns_;
        result.group                = 16;
        result.layout               = QuantLayout::BlockScaleK16M128x4;
        result.scale_dtype          = DType::FP8_E4M3FN;
        result.ndim                 = 2;
        result.shape[0]             = rows_;
        result.shape[1]             = columns_;
        result.padded_shape[0]      = rows_;
        result.padded_shape[1]      = columns_;
        result.weight_scale_divisor = weight_scale_divisor_;
        result.input_scale_divisor  = input_scale_divisor_;
        result.weight_divisors =
            static_cast<std::uint8_t*>(storage_.p) + scale_offset_ + scale_plane_bytes_;
        result.weight_divisor_rows = divisor_rows_;
        return result;
    }

    int verify_rows(const std::string& label, const quantized_weight::PackedWeight& source,
                    std::int32_t destination_row) const {
        const std::int32_t source_rows = source.weight.n;
        const std::size_t code_bytes   = static_cast<std::size_t>(source_rows) * columns_ / 2;
        const std::size_t scale_bytes  = static_cast<std::size_t>(source_rows) * columns_ / 16;
        int failures                   = 0;
        failures +=
            verify_span(label + " code", source.payload.data(),
                        static_cast<std::size_t>(destination_row) * columns_ / 2, code_bytes);
        failures += verify_span(
            label + " scale", source.payload.data() + source.scale_plane_offset,
            scale_offset_ + static_cast<std::size_t>(destination_row) * columns_ / 16, scale_bytes);
        failures += verify_span(
            label + " divisor", source.payload.data() + source.weight_divisor_offset,
            scale_offset_ + scale_plane_bytes_ +
                static_cast<std::size_t>(destination_row / divisor_rows_) * sizeof(float),
            sizeof(float));
        return failures;
    }

private:
    int verify_span(const std::string& label, const std::uint8_t* expected, std::size_t offset,
                    std::size_t bytes) const {
        std::vector<std::uint8_t> actual(bytes);
        storage_.copy_to_host(actual.data(), bytes, offset);
        if (std::memcmp(actual.data(), expected, bytes) == 0) { return 0; }
        std::cerr << label << ": persistent weight was modified\n";
        return 1;
    }

    std::int32_t rows_;
    std::int32_t columns_;
    std::int32_t divisor_rows_;
    std::size_t code_plane_bytes_;
    std::size_t scale_offset_;
    std::size_t scale_plane_bytes_;
    DeviceBuffer storage_;
    float weight_scale_divisor_ = 1.0F;
    float input_scale_divisor_  = 1.0F;
};

class DeviceRowSplit {
public:
    DeviceRowSplit(QType qtype, std::int32_t rows, std::int32_t columns)
        : qtype_(qtype), rows_(rows), columns_(columns), geometry_(quant_geometry(qtype)),
          groups_per_row_(columns / geometry_.group),
          code_row_bytes_(static_cast<std::size_t>(groups_per_row_) *
                          geometry_.code_bytes_per_group),
          high_row_bytes_(static_cast<std::size_t>(groups_per_row_) *
                          geometry_.high_bytes_per_group),
          scale_row_bytes_(static_cast<std::size_t>(groups_per_row_) * sizeof(std::uint16_t)),
          codes_(static_cast<std::size_t>(rows) * code_row_bytes_),
          scales_(static_cast<std::size_t>(rows) * scale_row_bytes_) {
        codes_.fill(0);
        scales_.fill(0);
        if (high_row_bytes_ != 0) {
            high_ =
                std::make_unique<DeviceBuffer>(static_cast<std::size_t>(rows) * high_row_bytes_);
            high_->fill(0);
        }
    }

    void copy_rows(const quantized_weight::PackedWeight& source, std::int32_t destination_row) {
        const std::int32_t source_rows = source.weight.n;
        if (source.weight.qtype != qtype_ || source.weight.k != columns_ || source_rows < 1 ||
            destination_row < 0 || destination_row > rows_ - source_rows) {
            throw std::invalid_argument("sparse_moe test: invalid packed row copy");
        }
        codes_.copy_from_host(source.payload.data(),
                              static_cast<std::size_t>(source_rows) * code_row_bytes_,
                              static_cast<std::size_t>(destination_row) * code_row_bytes_);
        if (high_row_bytes_ != 0) {
            high_->copy_from_host(source.payload.data() + source.high_plane_offset,
                                  static_cast<std::size_t>(source_rows) * high_row_bytes_,
                                  static_cast<std::size_t>(destination_row) * high_row_bytes_);
        }
        scales_.copy_from_host(source.payload.data() + source.scale_plane_offset,
                               static_cast<std::size_t>(source_rows) * scale_row_bytes_,
                               static_cast<std::size_t>(destination_row) * scale_row_bytes_);
    }

    Weight weight() const {
        Weight result{};
        result.payload          = codes_.p;
        result.payload_bytes    = codes_.bytes + (high_ ? high_->bytes : 0) + scales_.bytes;
        result.high_plane_bytes = high_ ? high_->bytes : 0;
        result.qtype            = qtype_;
        result.group_size       = static_cast<std::uint32_t>(geometry_.group);
        result.qdata            = codes_.p;
        result.qhigh            = high_ ? high_->p : nullptr;
        result.scales           = scales_.p;
        result.n                = rows_;
        result.k                = columns_;
        result.group            = geometry_.group;
        result.layout           = QuantLayout::RowSplit;
        result.scale_dtype      = DType::FP16;
        result.ndim             = 2;
        result.shape[0]         = rows_;
        result.shape[1]         = columns_;
        result.padded_shape[0]  = rows_;
        result.padded_shape[1]  = columns_;
        return result;
    }

    int verify_rows(const std::string& label, const quantized_weight::PackedWeight& source,
                    std::int32_t destination_row) const {
        const std::int32_t source_rows = source.weight.n;
        int failures                   = 0;
        failures += verify_plane(label + " code", codes_, source.payload.data(),
                                 static_cast<std::size_t>(destination_row) * code_row_bytes_,
                                 static_cast<std::size_t>(source_rows) * code_row_bytes_);
        if (high_row_bytes_ != 0) {
            failures += verify_plane(label + " high", *high_,
                                     source.payload.data() + source.high_plane_offset,
                                     static_cast<std::size_t>(destination_row) * high_row_bytes_,
                                     static_cast<std::size_t>(source_rows) * high_row_bytes_);
        }
        failures += verify_plane(label + " scale", scales_,
                                 source.payload.data() + source.scale_plane_offset,
                                 static_cast<std::size_t>(destination_row) * scale_row_bytes_,
                                 static_cast<std::size_t>(source_rows) * scale_row_bytes_);
        return failures;
    }

private:
    static int verify_plane(const std::string& label, const DeviceBuffer& device,
                            const std::uint8_t* expected, std::size_t offset, std::size_t bytes) {
        std::vector<std::uint8_t> actual(bytes);
        device.copy_to_host(actual.data(), bytes, offset);
        if (std::memcmp(actual.data(), expected, bytes) == 0) { return 0; }
        std::cerr << label << ": persistent weight was modified\n";
        return 1;
    }

    QType qtype_;
    std::int32_t rows_;
    std::int32_t columns_;
    QuantGeometry geometry_;
    std::int32_t groups_per_row_;
    std::size_t code_row_bytes_;
    std::size_t high_row_bytes_;
    std::size_t scale_row_bytes_;
    DeviceBuffer codes_;
    std::unique_ptr<DeviceBuffer> high_;
    DeviceBuffer scales_;
};

Weight dense_bf16_weight(void* data, std::int32_t rows, std::int32_t columns) {
    Weight result{};
    result.payload         = data;
    result.payload_bytes   = static_cast<std::uint64_t>(rows) * columns * sizeof(std::uint16_t);
    result.qtype           = QType::BF16;
    result.qdata           = data;
    result.n               = rows;
    result.k               = columns;
    result.layout          = QuantLayout::Contiguous;
    result.ndim            = 2;
    result.shape[0]        = rows;
    result.shape[1]        = columns;
    result.padded_shape[0] = rows;
    result.padded_shape[1] = columns;
    return result;
}

struct RoutePattern {
    std::array<int, kTopK> selected;
    int tied_excluded = -1;
};

constexpr std::array<RoutePattern, 3> kRoutePatterns{{
    {{{255, 0, 17, 31, 63, 127, 191, 223}}, -1},
    {{{0, 17, 31, 63, 127, 191, 223, 254}}, 255},
    {{{223, 191, 127, 63, 31, 17, 0, 255}}, -1},
}};

std::vector<float> make_input(int pattern) {
    std::vector<float> input(kHidden);
    input[0] = 1.0f;
    for (int column = 1; column < kHidden; ++column) {
        input[column] = 0.025f + static_cast<float>((column * 7 + pattern * 11) % 19) * 0.002f;
    }
    for (std::size_t marker = 0; marker < kRoutePatterns.size(); ++marker) {
        input[kHidden - static_cast<int>(kRoutePatterns.size()) + static_cast<int>(marker)] = 0.0f;
    }
    input[kHidden - static_cast<int>(kRoutePatterns.size()) + pattern] = 1.0f;
    round_to_bf16(input);
    return input;
}

std::vector<float> make_residual(int pattern) {
    std::vector<float> residual(kHidden);
    for (int row = 0; row < kHidden; ++row) {
        residual[row] = 0.125f + static_cast<float>((row * 5 + pattern * 13) % 23) * 0.003f;
    }
    round_to_bf16(residual);
    return residual;
}

std::vector<float> make_router() {
    std::vector<float> router(static_cast<std::size_t>(kExperts + 1) * kHidden);
    for (int row = 0; row < kExperts + 1; ++row) {
        for (int column = 0; column < kHidden; ++column) {
            const int pattern = (column * 13 + 5) % 17 - 8;
            router[static_cast<std::size_t>(row) * kHidden + column] =
                static_cast<float>(pattern) * 0.001f;
        }
    }
    for (int expert = 0; expert < kExperts; ++expert) {
        router[static_cast<std::size_t>(expert) * kHidden] -= 8.0f;
    }
    for (std::size_t pattern = 0; pattern < kRoutePatterns.size(); ++pattern) {
        const int marker =
            kHidden - static_cast<int>(kRoutePatterns.size()) + static_cast<int>(pattern);
        const RoutePattern& route = kRoutePatterns[pattern];
        for (int rank = 0; rank < kTopK; ++rank) {
            const float score =
                rank == kTopK - 1 && route.tied_excluded >= 0 ? 2.0f : 4.0f - 0.25f * rank;
            router[static_cast<std::size_t>(route.selected[rank]) * kHidden + marker] +=
                score + 8.0f;
        }
        if (route.tied_excluded >= 0) {
            router[static_cast<std::size_t>(route.tied_excluded) * kHidden + marker] += 10.0f;
        }
    }
    router[static_cast<std::size_t>(kExperts) * kHidden] += 0.375f;
    round_to_bf16(router);
    return router;
}

std::vector<float> make_gate_up(std::int32_t rows, std::int32_t columns, std::uint32_t seed,
                                float expert_factor) {
    std::vector<float> source(static_cast<std::size_t>(rows) * columns);
    const std::int32_t split = rows / 2;
    for (std::int32_t row = 0; row < rows; ++row) {
        const float bias       = row < split ? 0.75f : 1.15f;
        const float row_factor = 1.0f + static_cast<float>((row + seed) % 7) * 0.025f;
        for (std::int32_t column = 0; column < columns; ++column) {
            const int pattern = static_cast<int>((row * 11LL + column * 5LL + seed) % 15) - 7;
            source[static_cast<std::size_t>(row) * columns + column] =
                0.008f * expert_factor * row_factor * (static_cast<float>(pattern) + bias);
        }
    }
    return source;
}

std::vector<float> make_down(std::int32_t rows, std::int32_t columns, std::uint32_t seed,
                             float expert_factor) {
    std::vector<float> source(static_cast<std::size_t>(rows) * columns);
    for (std::int32_t row = 0; row < rows; ++row) {
        const float bias = 0.45f + static_cast<float>((row + seed) % 5) * 0.08f;
        for (std::int32_t column = 0; column < columns; ++column) {
            const int pattern = static_cast<int>((row * 7LL + column * 13LL + seed) % 17) - 8;
            source[static_cast<std::size_t>(row) * columns + column] =
                0.007f * expert_factor * (static_cast<float>(pattern) + bias);
        }
    }
    return source;
}

// Gate and up are quantised apart in every published checkpoint, so each is packed on its own
// with its own divisor and the two are stacked into one plane. This takes one of them out of the
// generator's combined matrix.
std::vector<float> take_rows(const std::vector<float>& matrix, std::int32_t columns,
                             std::int32_t begin, std::int32_t rows) {
    const auto first = matrix.begin() + static_cast<std::size_t>(begin) * columns;
    return std::vector<float>(first, first + static_cast<std::size_t>(rows) * columns);
}

struct HostExpert {
    int id;
    quantized_weight::PackedWeight gate;
    quantized_weight::PackedWeight up;
    quantized_weight::PackedWeight down;
};

const HostExpert& find_expert(const std::vector<HostExpert>& experts, int id) {
    const auto found = std::find_if(experts.begin(), experts.end(),
                                    [id](const HostExpert& expert) { return expert.id == id; });
    if (found == experts.end()) {
        throw std::logic_error("sparse_moe oracle selected an unpopulated expert");
    }
    return *found;
}

template <class Function>
void parallel_rows(std::int32_t rows, Function&& function) {
    const unsigned available   = std::max(1U, std::thread::hardware_concurrency());
    const std::int32_t threads = std::min(rows, static_cast<std::int32_t>(available));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int32_t thread = 0; thread < threads; ++thread) {
        const std::int32_t begin =
            static_cast<std::int32_t>((static_cast<std::int64_t>(rows) * thread) / threads);
        const std::int32_t end =
            static_cast<std::int32_t>((static_cast<std::int64_t>(rows) * (thread + 1)) / threads);
        workers.emplace_back([&, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) { function(row); }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
}

double dot_fp64(const std::vector<float>& matrix, std::int32_t row, std::int32_t columns,
                const std::vector<double>& input) {
    const float* weights = matrix.data() + static_cast<std::size_t>(row) * columns;
    double result        = 0.0;
    for (std::int32_t column = 0; column < columns; ++column) {
        result += static_cast<double>(weights[column]) * input[column];
    }
    return result;
}

// The one SparseMoe oracle. It directly evaluates the complete public formula from represented
// BF16 values and independently decoded logical weights, with FP64 accumulation throughout.
// It has no production route, staging cast, workspace dtype, reduction tree, or output rounding.
// `swapped` evaluates silu(up) * gate instead: the control for the [gate; up] order the
// converter writes and the kernels read.
double swiglu(double gate, double up, bool swapped) {
    const double a = swapped ? up : gate;
    const double b = swapped ? gate : up;
    return (a / (1.0 + std::exp(-a))) * b;
}

// `four_bits`: the arithmetic of the NVFP4 prompt route, which rounds an expert's input to four
// bits for gate and up, stores both and their product in BF16, and rounds the product to four bits
// for down. An oracle over the exact activations is 18 % off it.
std::vector<double>
sparse_moe_oracle(const std::vector<float>& input, const std::vector<float>& residual,
                  const std::vector<float>& router, const std::vector<HostExpert>& experts,
                  const quantized_weight::PackedWeight& shared_gate,
                  const quantized_weight::PackedWeight& shared_up,
                  const quantized_weight::PackedWeight& shared_down,
                  const RoutePattern& intended_route, bool swapped, bool four_bits) {
    const std::vector<double> x(input.begin(), input.end());
    std::vector<double> scores(kExperts + 1);
    parallel_rows(kExperts + 1,
                  [&](std::int32_t row) { scores[row] = dot_fp64(router, row, kHidden, x); });

    std::vector<int> ranked(kExperts);
    std::iota(ranked.begin(), ranked.end(), 0);
    std::sort(ranked.begin(), ranked.end(), [&](int left, int right) {
        return scores[left] > scores[right] || (scores[left] == scores[right] && left < right);
    });

    std::array<int, kTopK> selected{};
    std::array<double, kTopK> route_weight{};
    double route_denominator = 0.0;
    for (int route = 0; route < kTopK; ++route) {
        selected[route]     = ranked[route];
        route_weight[route] = std::exp(scores[selected[route]] - scores[selected[0]]);
        route_denominator += route_weight[route];
    }
    for (double& weight : route_weight) { weight /= route_denominator; }
    if (selected != intended_route.selected) {
        throw std::logic_error("sparse_moe test router did not create its intended ordered top-8");
    }
    const double shared_scale = 1.0 / (1.0 + std::exp(-scores[kExperts]));

    const auto seen_by = [&](const quantized_weight::PackedWeight& matrix,
                             std::vector<double> activation) {
        return four_bits ? nvfp4_a4_activation(activation, matrix.weight.input_scale_divisor)
                         : std::move(activation);
    };
    const auto stored = [&](double value) {
        return four_bits ? static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(value))))
                         : value;
    };
    // What down sees of the expert's activation.
    const auto activation = [&](const quantized_weight::PackedWeight& gate,
                                const quantized_weight::PackedWeight& up,
                                const quantized_weight::PackedWeight& down) {
        const std::vector<double> gate_input = seen_by(gate, x), up_input = seen_by(up, x);
        std::vector<double> out(kIntermediate);
        parallel_rows(kIntermediate, [&](std::int32_t row) {
            out[row] =
                stored(swiglu(stored(dot_fp64(gate.dequant, row, kHidden, gate_input)),
                              stored(dot_fp64(up.dequant, row, kHidden, up_input)), swapped));
        });
        return seen_by(down, std::move(out));
    };
    std::array<std::vector<double>, kTopK> routed_activation;
    for (int route = 0; route < kTopK; ++route) {
        const HostExpert& expert = find_expert(experts, selected[route]);
        routed_activation[route] = activation(expert.gate, expert.up, expert.down);
    }
    const std::vector<double> shared_activation = activation(shared_gate, shared_up, shared_down);

    std::vector<double> output(kHidden);
    parallel_rows(kHidden, [&](std::int32_t row) {
        double value = static_cast<double>(residual[row]);
        for (int route = 0; route < kTopK; ++route) {
            const HostExpert& expert = find_expert(experts, selected[route]);
            value += route_weight[route] *
                     dot_fp64(expert.down.dequant, row, kIntermediate, routed_activation[route]);
        }
        value +=
            shared_scale * dot_fp64(shared_down.dequant, row, kIntermediate, shared_activation);
        output[row] = value;
    });
    return output;
}

struct CodecProfile {
    const char* name;
    QType routed_gate_up;
    QType routed_down;
    QType shared;
    const ReductionCriterion* tolerance;
    // The token count at which this profile starts quantising its activations; zero where no route
    // of the profile does.
    std::int32_t quantized_activation_from;
    std::span<const std::int32_t> token_cases;
    bool verify_graph_replay;
};

// The four expert matrices take whichever storage the profile names; nothing else in the
// fixture depends on which.
class ExpertPlane {
public:
    ExpertPlane(QType qtype, std::int32_t rows, std::int32_t columns, std::int32_t divisor_rows) {
        if (qtype == QType::NVFP4) {
            nvfp4_.emplace(rows, columns, divisor_rows);
        } else {
            row_split_.emplace(qtype, rows, columns);
        }
    }

    void copy_rows(const quantized_weight::PackedWeight& source, std::int32_t destination_row) {
        if (nvfp4_) {
            nvfp4_->copy_rows(source, destination_row);
        } else {
            row_split_->copy_rows(source, destination_row);
        }
    }

    Weight weight() const { return nvfp4_ ? nvfp4_->weight() : row_split_->weight(); }

    int verify_rows(const std::string& label, const quantized_weight::PackedWeight& source,
                    std::int32_t destination_row) const {
        return nvfp4_ ? nvfp4_->verify_rows(label, source, destination_row)
                      : row_split_->verify_rows(label, source, destination_row);
    }

private:
    std::optional<DeviceNvfp4> nvfp4_;
    std::optional<DeviceRowSplit> row_split_;
};

float decode_e4m3_scale(std::uint8_t bits) {
    const int exponent = (bits >> 3) & 15;
    const int mantissa = bits & 7;
    const float value  = exponent == 0
                             ? std::ldexp(static_cast<float>(mantissa) / 8.0F, -6)
                             : std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F, exponent - 7);
    return ((bits >> 7) & 1) != 0 ? -value : value;
}

// The oracle needs the values the weight represents. Rather than quantise a second time and risk
// disagreeing with the packer, decode the payload the packer produced: by construction those are
// the values, and the decode is the format's own definition.
std::vector<float> decode_nvfp4_payload(const quantized_weight::PackedWeight& packed,
                                        std::int32_t n, std::int32_t k) {
    static constexpr float kMagnitude[8]{0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    std::vector<float> out(static_cast<std::size_t>(n) * k);
    const std::int32_t k_tiles = k / 64;
    const float inverse        = 1.0F / packed.weight.weight_scale_divisor;
    for (std::int32_t row = 0; row < n; ++row) {
        const std::int32_t row_tile  = row / 128;
        const std::int32_t row_inner = row % 128;
        for (std::int32_t column = 0; column < k; ++column) {
            const std::uint8_t byte =
                packed.payload[static_cast<std::size_t>(row) * k / 2 + column / 2];
            const unsigned nibble    = (column & 1) != 0 ? (byte >> 4) : (byte & 0x0fU);
            const std::int32_t group = column / 16;
            const std::size_t scale_at =
                static_cast<std::size_t>(packed.scale_plane_offset) +
                static_cast<std::size_t>(row_tile * k_tiles + group / 4) * 512U +
                static_cast<std::size_t>(row_inner % 32) * 16U +
                static_cast<std::size_t>(row_inner / 32) * 4U + static_cast<std::size_t>(group % 4);
            const float magnitude = kMagnitude[nibble & 7U];
            out[static_cast<std::size_t>(row) * k + column] =
                ((nibble & 8U) != 0 ? -magnitude : magnitude) *
                decode_e4m3_scale(packed.payload[scale_at]) * inverse;
        }
    }
    return out;
}

// A patterned NVFP4 matrix carries its own values; the groupwise path quantises the fixture's.
// Either way the oracle reads the represented values this returns.
quantized_weight::PackedWeight pack_expert(QType qtype, const std::vector<float>& values,
                                           std::int32_t n, std::int32_t k, std::uint32_t seed,
                                           float weight_divisor = 0.125F) {
    if (qtype == QType::NVFP4) {
        quantized_weight::PatternedWeightOptions options;
        options.weight_scale_divisor = weight_divisor;
        options.input_scale_divisor  = 3.5F;
        quantized_weight::PackedWeight packed =
            quantized_weight::make_patterned_weight(QType::NVFP4, n, k, seed, options);
        packed.dequant = decode_nvfp4_payload(packed, n, k);
        return packed;
    }
    return quantized_weight::pack_row_split_lowbit(values, n, k, qtype);
}

class SparseMoeFixture {
public:
    explicit SparseMoeFixture(const CodecProfile& profile)
        : profile_(profile), router_(make_router()), router_bits_(bf16_bits(router_)),
          device_router_(to_device(router_bits_)),
          routed_gate_(profile.routed_gate_up, kRoutedGateRows, kHidden, kIntermediate),
          routed_down_(profile.routed_down, kRoutedDownRows, kIntermediate, kHidden),
          shared_gate_(profile.shared, kSharedGateRows, kHidden, kIntermediate),
          shared_down_device_(profile.shared, kHidden, kIntermediate, kHidden) {
        for (int pattern = 0; pattern < static_cast<int>(kRoutePatterns.size()); ++pattern) {
            inputs_.push_back(make_input(pattern));
            residuals_.push_back(make_residual(pattern));
        }

        std::vector<int> expert_ids;
        for (const RoutePattern& route : kRoutePatterns) {
            for (int expert : route.selected) {
                if (std::find(expert_ids.begin(), expert_ids.end(), expert) == expert_ids.end()) {
                    expert_ids.push_back(expert);
                }
            }
        }
        std::sort(expert_ids.begin(), expert_ids.end());
        // A published checkpoint quantises every expert matrix on its own, so no two of them share
        // a divisor. Here they differ by construction, which is what makes a lookup that ignores
        // the row visible to the oracle.
        const auto expert_divisor = [](int expert, int matrix) {
            return 0.0625F * (1.0F + static_cast<float>((expert * 7 + matrix * 3) % 13) * 0.25F);
        };
        for (int expert : expert_ids) {
            const float factor       = 0.8f + static_cast<float>((expert * 3) % 11) * 0.045f;
            const std::uint32_t seed = 100U + static_cast<std::uint32_t>(expert);
            const std::vector<float> gate_up_source =
                make_gate_up(kExpertGateRows, kHidden, seed, factor);
            auto gate = pack_expert(profile.routed_gate_up,
                                    take_rows(gate_up_source, kHidden, 0, kIntermediate),
                                    kIntermediate, kHidden, seed, expert_divisor(expert, 0));
            // A different seed, not just a different divisor: the NVFP4 packer derives its codes
            // from the seed, so one seed for both halves would leave them bit-identical and a route
            // that read the wrong half would look right.
            auto up =
                pack_expert(profile.routed_gate_up,
                            take_rows(gate_up_source, kHidden, kIntermediate, kIntermediate),
                            kIntermediate, kHidden, seed ^ 0x9e3779b9U, expert_divisor(expert, 1));
            auto down =
                pack_expert(profile.routed_down,
                            make_down(kHidden, kIntermediate,
                                      300U + static_cast<std::uint32_t>(expert), factor),
                            kHidden, kIntermediate, 300U + static_cast<std::uint32_t>(expert),
                            expert_divisor(expert, 2));
            routed_gate_.copy_rows(gate, expert * kExpertGateRows);
            routed_gate_.copy_rows(up, expert * kExpertGateRows + kIntermediate);
            routed_down_.copy_rows(down, expert * kHidden);
            experts_.push_back({expert, std::move(gate), std::move(up), std::move(down)});
        }

        const std::vector<float> shared_source =
            make_gate_up(kSharedGateRows, kHidden, 0x512U, 0.93f);
        shared_gate_host_ =
            pack_expert(profile.shared, take_rows(shared_source, kHidden, 0, kIntermediate),
                        kIntermediate, kHidden, 0x512U, 0.3125F);
        shared_up_host_ = pack_expert(
            profile.shared, take_rows(shared_source, kHidden, kIntermediate, kIntermediate),
            kIntermediate, kHidden, 0x513U, 0.4375F);
        shared_down_host_ =
            pack_expert(profile.shared, make_down(kHidden, kIntermediate, 0x731U, 0.87f), kHidden,
                        kIntermediate, 0x731U);
        shared_gate_.copy_rows(shared_gate_host_, 0);
        shared_gate_.copy_rows(shared_up_host_, kIntermediate);
        shared_down_device_.copy_rows(shared_down_host_, 0);

        for (int pattern = 0; pattern < static_cast<int>(kRoutePatterns.size()); ++pattern) {
            const auto oracle = [&](bool swapped, bool four_bits) {
                return sparse_moe_oracle(inputs_[pattern], residuals_[pattern], router_, experts_,
                                         shared_gate_host_, shared_up_host_, shared_down_host_,
                                         kRoutePatterns[pattern], swapped, four_bits);
            };
            exact_.references.push_back(oracle(false, false));
            exact_.swapped.push_back(oracle(true, false));
            if (profile.quantized_activation_from != 0) {
                four_bits_.references.push_back(oracle(false, true));
                four_bits_.swapped.push_back(oracle(true, true));
            }
        }
    }

    int run(DeviceExecutionView execution, std::int32_t tokens, int first_pattern,
            bool graph_replay) {
        const std::string label = std::string(profile_.name) + " T=" + std::to_string(tokens);
        std::vector<float> input(static_cast<std::size_t>(kHidden) * tokens);
        std::vector<float> residual(static_cast<std::size_t>(kHidden) * tokens);
        std::vector<double> reference(static_cast<std::size_t>(kHidden) * tokens);
        std::vector<double> swapped(reference.size());
        const Oracles& oracles =
            profile_.quantized_activation_from != 0 &&
                    (ops::prefill_routes_active() || ops::invariant_routes_active() ||
                     tokens >= profile_.quantized_activation_from)
                ? four_bits_
                : exact_;
        for (std::int32_t token = 0; token < tokens; ++token) {
            const int pattern = (first_pattern + token) % static_cast<int>(kRoutePatterns.size());
            std::copy(inputs_[pattern].begin(), inputs_[pattern].end(),
                      input.begin() + static_cast<std::size_t>(token) * kHidden);
            std::copy(residuals_[pattern].begin(), residuals_[pattern].end(),
                      residual.begin() + static_cast<std::size_t>(token) * kHidden);
            std::copy(oracles.references[pattern].begin(), oracles.references[pattern].end(),
                      reference.begin() + static_cast<std::size_t>(token) * kHidden);
            std::copy(oracles.swapped[pattern].begin(), oracles.swapped[pattern].end(),
                      swapped.begin() + static_cast<std::size_t>(token) * kHidden);
        }

        const std::vector<std::uint16_t> input_bits    = bf16_bits(input);
        const std::vector<std::uint16_t> residual_bits = bf16_bits(residual);
        DeviceBuffer device_input                      = to_device(input_bits);
        DeviceBuffer residual_seed                     = to_device(residual_bits);
        GuardedBf16Output destination_storage(residual.size());
        cuda_check(cudaMemcpy(destination_storage.data(), residual_seed.p, residual_seed.bytes,
                              cudaMemcpyDeviceToDevice),
                   "seed SparseMoe destination");

        const ops::SparseMoeWeights weights{
            dense_bf16_weight(device_router_.p, kExperts + 1, kHidden),
            routed_gate_.weight(),
            routed_down_.weight(),
            shared_gate_.weight(),
            shared_down_device_.weight(),
        };
        Tensor x(device_input.p, DType::BF16, {kHidden, tokens});
        Tensor destination(destination_storage.data(), DType::BF16, {kHidden, tokens});
        const std::size_t workspace_bytes = ops::sparse_moe_workspace_capacity_bytes(
            weights.routed_gate_up.qtype, weights.routed_down.qtype, tokens, tokens);
        WorkspaceArena workspace(workspace_bytes);

        if (tokens == 1 && profile_.verify_graph_replay) {
            for (const std::int32_t sm_count : {0, -1}) {
                bool rejected = false;
                try {
                    ops::sparse_moe(x, weights, ops::SparseMoeEpilogue::AddResidual, destination,
                                    workspace, {execution.stream, sm_count});
                } catch (const std::invalid_argument&) { rejected = true; }
                if (!rejected) {
                    std::cerr << label << ": accepted a nonpositive physical SM count\n";
                    return 1;
                }
            }
        }

        int wrong_replays = 0;
        if (graph_replay) {
            // The decode and small-T routes chain their kernels with programmatic dependent
            // launch. The graph fills the workspace with 0xFF (NaN, and -1 as an expert id) before
            // every replay, so a consumer that read a producer's result before griddepcontrol.wait
            // would see NaN rather than the previous replay's identical value; each of the
            // kPdlReplays replays must equal the eager call on a NaN-filled workspace bit for bit.
            cuda_check(cudaMemset(workspace.base(), 0xff, workspace.capacity()), "poison eager");
            ops::sparse_moe(x, weights, ops::SparseMoeEpilogue::AddResidual, destination, workspace,
                            execution);
            cuda_synchronize();
            const auto eager =
                from_device<std::uint16_t>(destination_storage.data(), residual.size());
            cudaStream_t stream  = nullptr;
            cudaGraph_t graph    = nullptr;
            cudaGraphExec_t exec = nullptr;
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                       "create SparseMoe graph stream");
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                       "begin SparseMoe graph capture");
            cuda_check(cudaMemcpyAsync(destination.data, residual_seed.p, destination.bytes(),
                                       cudaMemcpyDeviceToDevice, stream),
                       "capture SparseMoe residual seed");
            cuda_check(cudaMemsetAsync(workspace.base(), 0xff, workspace.capacity(), stream),
                       "capture SparseMoe workspace poison");
            ops::sparse_moe(x, weights, ops::SparseMoeEpilogue::AddResidual, destination, workspace,
                            execution.on_stream(stream));
            cuda_check(cudaStreamEndCapture(stream, &graph), "end SparseMoe graph capture");
            cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                       "instantiate SparseMoe graph");
            for (int replay = 0; replay < kPdlReplays; ++replay) {
                cuda_check(cudaGraphLaunch(exec, stream), "replay SparseMoe graph");
                cuda_check(cudaStreamSynchronize(stream), "synchronize SparseMoe graph");
                wrong_replays +=
                    from_device<std::uint16_t>(destination_storage.data(), residual.size()) != eager
                        ? 1
                        : 0;
            }
            std::printf("  REPLAY %s, workspace NaN-filled in the graph: %d of %d replays differ "
                        "from the eager call (must be 0)\n",
                        label.c_str(), wrong_replays, kPdlReplays);
            cuda_check(cudaGraphExecDestroy(exec), "destroy SparseMoe graph executable");
            cuda_check(cudaGraphDestroy(graph), "destroy SparseMoe graph");
            cuda_check(cudaStreamDestroy(stream), "destroy SparseMoe graph stream");
        } else {
            ops::sparse_moe(x, weights, ops::SparseMoeEpilogue::AddResidual, destination, workspace,
                            execution);
            cuda_synchronize();
        }

        const std::vector<double> got = destination_storage.values();
        int failures = verify_reduction(label, got, reference, *profile_.tolerance);
        failures += wrong_replays != 0 ? 1 : 0;
        // The control: the output against silu(up) * gate must fail the same bound, or the case
        // cannot tell the two halves of the gate/up plane apart.
        const ReductionStats control = compute_reduction_stats(
            got.data(), swapped.data(), static_cast<std::int64_t>(got.size()));
        const bool control_passes =
            reduction_passes(control, static_cast<std::int64_t>(got.size()), *profile_.tolerance);
        std::printf(
            "  CONTROL %s silu(up)*gate: rel_l2 vs output=%.4e (%.1fx limit) %s\n", label.c_str(),
            control.relative_l2, control.relative_l2 / profile_.tolerance->relative_l2,
            control_passes ? "PASSED - the bound cannot see a swapped plane" : "fails as it must");
        failures += control_passes ? 1 : 0;
        failures += destination_storage.verify_guards(label);
        failures +=
            verify_exact((label + " input preservation").c_str(),
                         from_device<std::uint16_t>(device_input, input_bits.size()), input_bits);
        if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
            std::cerr << label << ": workspace query/execution high-water mismatch\n";
            ++failures;
        }
        return failures;
    }

    // Two calls in flight on one GPU at once (#882), as two engines run them, each on its own
    // stream and workspace: T = tokens_a beside T = tokens_b. Both decode (T = 1: D1, 257 blocks)
    // or both small-T windows whose S1 selects (T <= 8: 1028 blocks) share one kernel's ticket.
    // Each grid's last-block ticket is the call's own, so every call gives the bytes it gives
    // alone. On one device counter both grids counted in, a block could elect itself last before
    // its grid had stored and select on the scores the workspace held from the previous call:
    // every call takes the next pattern, so those are another input's. Eager calls first, then
    // each stream's calls replayed from its graph.
    int run_streams(DeviceExecutionView execution, std::int32_t tokens_a, std::int32_t tokens_b) {
        constexpr int kCalls   = 6; // a multiple of the three patterns
        constexpr int kEager   = 500;
        constexpr int kReplays = 500;
        const int patterns     = static_cast<int>(kRoutePatterns.size());
        const ops::SparseMoeWeights weights{
            dense_bf16_weight(device_router_.p, kExperts + 1, kHidden),
            routed_gate_.weight(),
            routed_down_.weight(),
            shared_gate_.weight(),
            shared_down_device_.weight(),
        };

        struct Side {
            std::int32_t tokens = 0;
            std::vector<DeviceBuffer> x, residual, out;
            std::vector<std::vector<std::uint16_t>> want; // per first pattern, the call alone
            cudaStream_t stream = nullptr;
            std::unique_ptr<WorkspaceArena> workspace;
            cudaGraphExec_t graph = nullptr;
            int wrong             = 0;
        };

        std::array<Side, 2> sides;
        sides[0].tokens = tokens_a;
        sides[1].tokens = tokens_b;
        for (Side& side : sides) {
            const std::size_t elements = static_cast<std::size_t>(kHidden) * side.tokens;
            cuda_check(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking),
                       "create SparseMoe streams stream");
            side.workspace =
                std::make_unique<WorkspaceArena>(ops::sparse_moe_workspace_capacity_bytes(
                    weights.routed_gate_up.qtype, weights.routed_down.qtype, side.tokens,
                    side.tokens));
            for (int first = 0; first < patterns; ++first) {
                std::vector<float> input(elements), residual(elements);
                for (std::int32_t token = 0; token < side.tokens; ++token) {
                    const int pattern = (first + token) % patterns;
                    std::copy(inputs_[pattern].begin(), inputs_[pattern].end(),
                              input.begin() + static_cast<std::size_t>(token) * kHidden);
                    std::copy(residuals_[pattern].begin(), residuals_[pattern].end(),
                              residual.begin() + static_cast<std::size_t>(token) * kHidden);
                }
                side.x.push_back(to_device(bf16_bits(input)));
                side.residual.push_back(to_device(bf16_bits(residual)));
            }
            for (int call = 0; call < kCalls; ++call) side.out.emplace_back(elements * 2);
        }
        const auto enqueue = [&](Side& side, int call) {
            const auto first  = static_cast<std::size_t>(call % patterns);
            DeviceBuffer& out = side.out[static_cast<std::size_t>(call)];
            cuda_check(cudaMemcpyAsync(out.p, side.residual[first].p, out.bytes,
                                       cudaMemcpyDeviceToDevice, side.stream),
                       "seed SparseMoe streams destination");
            Tensor x(side.x[first].p, DType::BF16, {kHidden, side.tokens});
            Tensor destination(out.p, DType::BF16, {kHidden, side.tokens});
            ops::sparse_moe(x, weights, ops::SparseMoeEpilogue::AddResidual, destination,
                            *side.workspace, execution.on_stream(side.stream));
        };
        // The calls alone, one stream at a time.
        for (Side& side : sides) {
            for (int first = 0; first < patterns; ++first) {
                enqueue(side, first);
                cuda_synchronize(side.stream);
                side.want.push_back(from_device<std::uint16_t>(
                    side.out[static_cast<std::size_t>(first)], side.out[0].bytes / 2));
            }
        }
        const auto collect = [&](Side& side) {
            cuda_synchronize(side.stream);
            for (int call = 0; call < kCalls; ++call) {
                DeviceBuffer& out = side.out[static_cast<std::size_t>(call)];
                if (from_device<std::uint16_t>(out, out.bytes / 2) !=
                    side.want[static_cast<std::size_t>(call % patterns)]) {
                    ++side.wrong;
                }
            }
        };
        for (int round = 0; round < kEager; ++round) {
            for (int call = 0; call < kCalls; ++call) {
                for (Side& side : sides) enqueue(side, call);
            }
            for (Side& side : sides) collect(side);
        }
        int failures = 0;
        for (const Side& side : sides) {
            std::printf("  STREAMS %s T=%d (beside T=%d): %d of %d eager calls differ from the "
                        "call alone (must be 0)\n",
                        profile_.name, side.tokens, &side == &sides[0] ? tokens_b : tokens_a,
                        side.wrong, kEager * kCalls);
            failures += side.wrong != 0 ? 1 : 0;
        }
        for (Side& side : sides) {
            side.wrong        = 0;
            cudaGraph_t graph = nullptr;
            cuda_check(cudaStreamBeginCapture(side.stream, cudaStreamCaptureModeThreadLocal),
                       "begin SparseMoe streams capture");
            for (int call = 0; call < kCalls; ++call) enqueue(side, call);
            cuda_check(cudaStreamEndCapture(side.stream, &graph), "end SparseMoe streams capture");
            cuda_check(cudaGraphInstantiate(&side.graph, graph, nullptr, nullptr, 0),
                       "instantiate SparseMoe streams graph");
            cuda_check(cudaGraphDestroy(graph), "destroy SparseMoe streams graph");
        }
        for (int replay = 0; replay < kReplays; ++replay) {
            for (Side& side : sides) {
                cuda_check(cudaGraphLaunch(side.graph, side.stream), "replay SparseMoe streams");
            }
            for (Side& side : sides) collect(side);
        }
        for (Side& side : sides) {
            std::printf("  STREAMS %s T=%d (beside T=%d): %d of %d graph-replayed calls differ "
                        "from the call alone (must be 0)\n",
                        profile_.name, side.tokens, &side == &sides[0] ? tokens_b : tokens_a,
                        side.wrong, kReplays * kCalls);
            failures += side.wrong != 0 ? 1 : 0;
            cuda_check(cudaGraphExecDestroy(side.graph), "destroy SparseMoe streams graph exec");
            cuda_check(cudaStreamDestroy(side.stream), "destroy SparseMoe streams stream");
        }
        return failures;
    }

    int verify_persistent_inputs() const {
        int failures = 0;
        failures += verify_exact((std::string(profile_.name) + " router preservation").c_str(),
                                 from_device<std::uint16_t>(device_router_, router_bits_.size()),
                                 router_bits_);
        for (const HostExpert& expert : experts_) {
            failures += routed_gate_.verify_rows(
                std::string(profile_.name) + " routed gate expert " + std::to_string(expert.id),
                expert.gate, expert.id * kExpertGateRows);
            failures += routed_gate_.verify_rows(
                std::string(profile_.name) + " routed up expert " + std::to_string(expert.id),
                expert.up, expert.id * kExpertGateRows + kIntermediate);
            failures += routed_down_.verify_rows(
                std::string(profile_.name) + " routed down expert " + std::to_string(expert.id),
                expert.down, expert.id * kHidden);
        }
        failures += shared_gate_.verify_rows(std::string(profile_.name) + " shared gate",
                                             shared_gate_host_, 0);
        failures += shared_gate_.verify_rows(std::string(profile_.name) + " shared up",
                                             shared_up_host_, kIntermediate);
        failures += shared_down_device_.verify_rows(std::string(profile_.name) + " shared down",
                                                    shared_down_host_, 0);
        return failures;
    }

private:
    struct Oracles { // one a route pattern
        std::vector<std::vector<double>> references;
        std::vector<std::vector<double>> swapped;
    };

    const CodecProfile& profile_;
    std::vector<float> router_;
    std::vector<std::uint16_t> router_bits_;
    DeviceBuffer device_router_;
    ExpertPlane routed_gate_;
    ExpertPlane routed_down_;
    ExpertPlane shared_gate_;
    ExpertPlane shared_down_device_;
    std::vector<std::vector<float>> inputs_;
    std::vector<std::vector<float>> residuals_;
    std::vector<HostExpert> experts_;
    quantized_weight::PackedWeight shared_gate_host_;
    quantized_weight::PackedWeight shared_up_host_;
    quantized_weight::PackedWeight shared_down_host_;
    Oracles exact_, four_bits_;
};

// `streams`: also the two-stream check (SparseMoeFixture::run_streams), whose tickets do not
// depend on the codec: one profile runs it.
int run_profile(DeviceExecutionView execution, const CodecProfile& profile, bool streams) {
    SparseMoeFixture fixture(profile);
    int failures        = 0;
    std::size_t witness = 0;
    if (profile.routed_gate_up == QType::Q8_G32_FP16) {
        // A 257-row router needs 17 warps for each eight-token packet.
        const int edge = std::min(32, execution.multiprocessor_count / 17 * 8);
        if (edge > 0) {
            const ops::ScopedPrefillRoutes prefill;
            for (int n : {edge - 1, edge, edge + 1}) {
                failures += fixture.run(execution, n, 0, n == edge);
            }
        }
        // Both sides of the short router grid limit on this device.
        const int boundary = execution.multiprocessor_count / 17 * 32;
        if (boundary >= 32 && boundary <= 4096) {
            failures += fixture.run(execution, boundary, 0, true);
            failures += fixture.run(execution, boundary + 1, 0, true);
        }
    }
    for (std::size_t index = 0; index < profile.token_cases.size(); ++index) {
        const std::int32_t tokens = profile.token_cases[index];
        witness =
            std::max(witness, ops::sparse_moe_workspace_capacity_bytes(
                                  profile.routed_gate_up, profile.routed_down, tokens, tokens));
        // Decode starts with the exact top-8 boundary tie; multi-token cases cycle the tie,
        // high/low expert ids, and a different ordering of the same experts.
        failures +=
            fixture.run(execution, tokens, index == 0 ? 1 : 0, profile.verify_graph_replay && index <= 1);
    }
    if (profile.routed_down == QType::Q5_G64_FP16 || profile.routed_down == QType::Q6_G64_FP16) {
        // Interior small-T width with several cycles of the sparse input fixture.
        failures += fixture.run(execution, 17, 0, true);
    }
    if (profile.routed_gate_up == QType::NVFP4) {
        // Exercise both sides of the fused router limit and a partially filled
        // last route tile just before the 32/33 boundary.
        for (int t : {15, 16, 17, 31}) failures += fixture.run(execution, t, 0, true);
    }
    if (profile.routed_gate_up == QType::Q8_G32_FP16) {
        // Force prefill at the last fused down packet and over its limit.
        const ops::ScopedPrefillRoutes prefill;
        for (int t : {21, 24, 25, 30, 31, 32, 33}) {
            failures += fixture.run(execution, t, 0, t == 31 || t == 32);
        }
    }
    if (profile.routed_gate_up == QType::NVFP4) {
        // Force the SIMT path at widths normally sent to small-T. Test
        // all tails, both launch grids and the return to MMA.
        const ops::ScopedPrefillRoutes prefill;
        for (int t = 1; t <= 17; ++t) {
            failures += fixture.run(execution, t, 0, t == 8 || t == 9 || t == 13 || t == 16);
        }
    } else {
        // Force actual prefill, including widths normally handled by small-T.
        // Cross the tile and mask boundaries with the same tied router data.
        const ops::ScopedPrefillRoutes prefill;
        for (int t : {1, 7, 8, 9, 15, 16, 17}) {
            failures += fixture.run(execution, t, 0, t == 8 || t == 9 || t == 16);
        }
    }
    if (profile.routed_gate_up == QType::Q8_G32_FP16) {
        // Cross the last 8-column packet and the 64-column limit.
        const ops::ScopedPrefillRoutes prefill;
        for (int t : {55, 56, 57, 63, 64, 65}) {
            failures += fixture.run(execution, t, 0, t == 56 || t == 64);
        }
    }
    if (profile.routed_gate_up != QType::Q8_G32_FP16) {
        // Decode and the adaptive path would hide some of these shapes.
        // Seven experts occur in every row, forcing a second job above 32 columns.
        const ops::ScopedPrefillRoutes prefill;
        for (int t : {13, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 64, 65}) {
            failures += fixture.run(execution, t, 0, t == 32 || t == 33 || t == 64);
        }
    }
    const std::size_t interval = ops::sparse_moe_workspace_capacity_bytes(
        profile.routed_gate_up, profile.routed_down, 1, profile.token_cases.back());
    if (interval != witness) {
        std::cerr << profile.name << ": interval workspace capacity missed a route witness\n";
        ++failures;
    }
    if (profile.routed_down == QType::Q5_G64_FP16) {
        // Cross each boundary where one more segment first reads a partial tile.
        for (int t : {128, 129, 512, 513}) failures += fixture.run(execution, t, 0, false);
    }
    if (streams) {
        // Repeat D1 with a different shared gate and no top-8 boundary tie.
        failures += fixture.run(execution, 1, 0, true);
        failures += fixture.run_streams(execution, 1, 1); // D1 beside D1
        failures += fixture.run_streams(execution, 2, 4); // S1 beside S1
    }
    failures += fixture.verify_persistent_inputs();
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    // These are public-behavior cases, not route assertions. They exercise decode (T=1), the
    // Small-T supported-domain edges, each profile's first prefill T, the wide-prefill boundary,
    // and one call crossing the 4096-token internal slice without observing any private plan.
    constexpr std::array<std::int32_t, 8> kQ4Q5Tokens{{1, 2, 8, 9, 46, 47, 768, 4097}};
    // Cross both map schedules and test a long partial last route tile.
    constexpr std::array<std::int32_t, 10> kQ4Q6Tokens{
        {1, 2, 46, 47, 127, 128, 129, 257, 768, 2049}};
    // 4097 ends on a one-token slice, which is the only way a profile whose prefill starts at
    // twenty reaches the route's small-token branch.
    // Include a full source tile and a partial one in the
    // multi-rank token gather and cross the slice boundary.
    constexpr std::array<std::int32_t, 13> kQ8Q8Tokens{
        {1, 2, 5, 6, 19, 20, 63, 65, 192, 257, 385, 768, 4097}};
    // NVFP4 walks both frontiers: its Small-T edge and first prefill T, where the activation stops
    // being represented, and then the prefill tile boundary and the internal slice.
    constexpr std::array<std::int32_t, 15> kNvfp4Tokens{
        {1, 2, 3, 12, 13, 16, 17, 31, 32, 33, 63, 64, 65, 768, 4097}};
    const std::array<CodecProfile, 4> profiles{{
        {"sparse_moe q4+q5 a16", QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::Q8_G32_FP16,
         &kSparseMoeA16Tolerance, 0, kQ4Q5Tokens, true},
        {"sparse_moe q4+q6 a16", QType::Q4_G64_FP16, QType::Q6_G64_FP16, QType::Q8_G32_FP16,
         &kSparseMoeA16Tolerance, 0, kQ4Q6Tokens, true},
        {"sparse_moe q8+q8 a16", QType::Q8_G32_FP16, QType::Q8_G32_FP16, QType::Q8_G32_FP16,
         &kSparseMoeA16Tolerance, 0, kQ8Q8Tokens, true},
        {"sparse_moe nvfp4", QType::NVFP4, QType::NVFP4, QType::NVFP4, &kSparseMoeNvfp4Tolerance,
         kNvfp4QuantizedFrom, kNvfp4Tokens, true},
    }};

    DeviceContext context;
    // Fixture copies use the default stream; preserve their ordering with the eager call.
    const DeviceExecutionView execution = context.execution_view().on_stream(nullptr);
    int failures = 0;
    for (const CodecProfile& profile : profiles) {
        if (qtype_runs(profile.routed_gate_up, profile.name)) {
            failures += run_profile(execution, profile, &profile == &profiles.front());
        }
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " sparse_moe correctness\n";
    return failures == 0 ? 0 : 1;
}
