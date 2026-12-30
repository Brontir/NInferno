#include "core/weight.h"
#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring_shape.h"
#include "ops/generic/registered_claim.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_registry.h"
#include "ops/nvfp4_activation.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace ninferno::test::linear {
namespace {

constexpr std::size_t kOutputGuardBytes   = 256;
constexpr std::uint8_t kOutputGuardByte   = 0xa5;
constexpr std::uint8_t kOutputPoisonByte  = 0xff;
constexpr std::size_t kOutputScanWords    = 1U << 20;
constexpr int kOracleTBlock               = 8;
constexpr double kBf16UnitRoundoff        = 1.0 / 256.0;
constexpr double kA8QuantizationAllowance = 0.04;
constexpr double kA4QuantizationAllowance = 0.16;

// The criterion belongs to the activation compute path, not to a private kernel, schedule, or
// launcher selected inside that path. The relative-L2 allowance is one BF16 unit roundoff; the
// gross allowance covers final BF16 storage plus accumulation/reduction rounding.
constexpr ReductionCriterion tolerance_for(ActivationCompute activation_compute) {
    switch (activation_compute) {
    case ActivationCompute::A16:
        return {kBf16UnitRoundoff, kBf16UnitRoundoff, 2.0 * kBf16UnitRoundoff};
    case ActivationCompute::A8:
        return {kA8QuantizationAllowance, kBf16UnitRoundoff, 1.5 * kA8QuantizationAllowance};
    case ActivationCompute::A4:
        return {kA4QuantizationAllowance, kBf16UnitRoundoff, kA4QuantizationAllowance};
    }
    throw std::invalid_argument("linear test: unknown activation compute path");
}

std::size_t checked_elements(std::int32_t first, std::int32_t second, const char* label) {
    if (first <= 0 || second <= 0) {
        throw std::invalid_argument(std::string("linear test: invalid ") + label + " extent");
    }
    const auto a = static_cast<std::size_t>(first);
    const auto b = static_cast<std::size_t>(second);
    if (a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string("linear test: ") + label + " size overflow");
    }
    return a * b;
}

class GuardedOutput {
public:
    explicit GuardedOutput(std::size_t words)
        : storage_(words * sizeof(std::uint16_t), kOutputGuardBytes, kOutputGuardByte) {
        poison();
    }

    void* data() { return storage_.data(); }

    const void* data() const { return storage_.data(); }

    void poison() { storage_.fill(kOutputPoisonByte); }

    int verify_guards(std::string_view label) const { return storage_.verify_guards(label); }

private:
    GuardedDeviceBuffer storage_;
};

std::vector<std::int32_t> all_indices(std::int32_t extent) {
    std::vector<std::int32_t> indices(static_cast<std::size_t>(extent));
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
}

std::vector<std::int32_t> sampled_indices(std::int32_t extent) {
    std::vector<std::int32_t> result;
    constexpr std::int32_t kSamples = 32;
    for (std::int32_t sample = 0; sample < kSamples; ++sample) {
        const std::int32_t index = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(extent - 1) * sample) / (kSamples - 1));
        if (index >= 0 && index < extent &&
            std::find(result.begin(), result.end(), index) == result.end()) {
            result.push_back(index);
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

std::uint32_t mixed(std::uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352dU;
    v ^= v >> 15;
    v *= 0x846ca68bU;
    return v ^ (v >> 16);
}

// The binades the tokens' largest values cover, and those of a token's superblocks (256 values)
// below its own. An FP4 activation's scales are E4M3 values: they hold fewer.
struct Spread {
    int tokens, superblocks;
};

constexpr Spread spread_of(ActivationCompute compute) {
    return compute == ActivationCompute::A4 ? Spread{4, 2} : Spread{12, 3};
}

// Hashed multiples of 1/256 in [-1/2, 1/2), exact in BF16, times a power of two of the token
// (linear_token_scale) and one of the superblock: a kernel that takes another token's scale, or
// another superblock's values, gives another answer.
std::vector<std::uint16_t> make_activation(std::int32_t k, std::int32_t t, std::uint32_t seed,
                                           ActivationCompute activation_compute) {
    const std::size_t elements = checked_elements(k, t, "activation");
    const auto below = static_cast<std::uint32_t>(spread_of(activation_compute).superblocks);
    std::vector<std::uint16_t> result(elements);
    in_parallel(t, std::int64_t{16} * k * t, [&](std::int32_t first, std::int32_t last) {
        for (std::int32_t token = first; token < last; ++token) {
            const std::uint32_t row = seed ^ (static_cast<std::uint32_t>(token) * 0x85ebca6bU);
            const float scale       = linear_token_scale(token, seed, activation_compute) / 256.0F;
            for (std::int32_t begin = 0; begin < k; begin += 256) {
                const std::uint32_t h =
                    mixed(row ^ (static_cast<std::uint32_t>(begin + 1) * 0xc2b2ae35U));
                const float unit = std::ldexp(scale, -static_cast<int>(h % (below + 1)));
                for (std::int32_t column = begin; column < std::min(begin + 256, k); ++column) {
                    const std::uint32_t code =
                        mixed(row ^ (static_cast<std::uint32_t>(column) * 0x9e3779b9U)) & 0xffU;
                    result[static_cast<std::size_t>(token) * k + column] =
                        test::f32_to_bf16(static_cast<float>(static_cast<int>(code) - 128) * unit);
                }
            }
        }
    });
    return result;
}

std::vector<float> materialize_activation(const std::vector<std::uint16_t>& bits, std::int32_t k,
                                          std::span<const std::int32_t> columns) {
    std::vector<float> result(
        checked_elements(k, static_cast<std::int32_t>(columns.size()), "oracle activation"));
    for (std::size_t oracle_column = 0; oracle_column < columns.size(); ++oracle_column) {
        const std::uint16_t* source =
            bits.data() + static_cast<std::size_t>(columns[oracle_column]) * k;
        float* destination = result.data() + oracle_column * static_cast<std::size_t>(k);
        for (std::int32_t column = 0; column < k; ++column) {
            destination[column] = test::bf16_to_f32(source[column]);
        }
    }
    return result;
}

struct OutputRead {
    int failures = 0;
    std::vector<double> selected;
};

OutputRead read_output(const void* device, std::int32_t n, std::int32_t t,
                       std::span<const std::int32_t> rows, std::span<const std::int32_t> columns,
                       std::string_view label) {
    const std::size_t total_words = checked_elements(n, t, "output");
    std::vector<std::size_t> wanted;
    wanted.reserve(rows.size() * columns.size());
    for (const std::int32_t column : columns) {
        for (const std::int32_t row : rows) {
            wanted.push_back(static_cast<std::size_t>(column) * n + static_cast<std::size_t>(row));
        }
    }

    OutputRead result;
    result.selected.resize(wanted.size());
    std::vector<std::uint16_t> chunk(std::min(kOutputScanWords, total_words));
    std::size_t wanted_index    = 0;
    std::size_t poison_count    = 0;
    std::size_t nonfinite_count = 0;
    for (std::size_t begin = 0; begin < total_words; begin += chunk.size()) {
        const std::size_t count = std::min(chunk.size(), total_words - begin);
        cuda_check(
            cudaMemcpy(chunk.data(),
                       static_cast<const std::uint8_t*>(device) + begin * sizeof(std::uint16_t),
                       count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
            "copy linear output");
        for (std::size_t index = 0; index < count; ++index) {
            const std::uint16_t bits = chunk[index];
            if (bits == 0xffffU) { ++poison_count; }
            if ((bits & 0x7f80U) == 0x7f80U) { ++nonfinite_count; }
        }
        while (wanted_index < wanted.size() && wanted[wanted_index] < begin + count) {
            result.selected[wanted_index] =
                static_cast<double>(test::bf16_to_f32(chunk[wanted[wanted_index] - begin]));
            ++wanted_index;
        }
    }
    if (poison_count != 0) {
        std::cerr << label << ": output retains " << poison_count << " poison values\n";
        ++result.failures;
    }
    if (nonfinite_count != 0) {
        std::cerr << label << ": output contains " << nonfinite_count << " non-finite values\n";
        ++result.failures;
    }
    return result;
}

// `references` as run_shape makes them, columns past the call's left out. An FP4 path's call meets
// the 16-bit allowance against one of its two.
int compare_output(std::string_view label, std::vector<double> actual,
                   std::vector<std::vector<double>> references, std::span<const double> sizes,
                   ActivationCompute activation_compute) {
    divide_by_token(actual, sizes);
    for (auto& reference : references) {
        reference.resize(actual.size());
        divide_by_token(reference, sizes);
    }
    const auto count = static_cast<std::int64_t>(actual.size());
    if (activation_compute == ActivationCompute::A4) {
        activation_compute = ActivationCompute::A16;
        const ReductionStats stats =
            compute_reduction_stats(actual.data(), references.front().data(), count);
        if (reduction_passes(stats, count, tolerance_for(activation_compute))) return 0;
    }
    return verify_reduction(label, actual, references.back(), tolerance_for(activation_compute));
}

} // namespace

void in_parallel(std::int32_t count, std::int64_t work,
                 const std::function<void(std::int32_t, std::int32_t)>& body) {
    const std::int64_t cores = std::thread::hardware_concurrency();
    // 2^21 multiply-adds take half a millisecond; on a busy machine a thread takes as long to
    // start.
    const std::int64_t parts =
        std::max<std::int64_t>(1, std::min({work >> 21, std::int64_t{count}, cores}));
    const auto begin = [&](std::int64_t part) {
        return static_cast<std::int32_t>(count * part / parts);
    };
    std::vector<std::future<void>> others;
    for (std::int64_t part = 1; part < parts; ++part) {
        others.push_back(std::async(std::launch::async, body, begin(part), begin(part + 1)));
    }
    body(0, begin(1));
    for (auto& other : others) other.get();
}

std::vector<float> decoded_rows(const quantized_weight::PackedWeight& weight,
                                std::span<const std::int32_t> rows) {
    const auto k = static_cast<std::size_t>(weight.weight.k);
    std::vector<float> values(rows.size() * k);
    in_parallel(
        static_cast<std::int32_t>(rows.size()), static_cast<std::int64_t>(32 * values.size()),
        [&](std::int32_t first, std::int32_t last) {
            const auto part =
                quantized_weight::materialize_rows_fp32(weight, rows.subspan(first, last - first));
            std::copy(part.begin(), part.end(),
                      values.begin() + static_cast<std::ptrdiff_t>(first * k));
        });
    return values;
}

float linear_token_scale(std::int32_t token, std::uint32_t seed, ActivationCompute compute) {
    const int binades = spread_of(compute).tokens;
    const auto h = mixed((seed * 0x9e3779b9U) ^ (static_cast<std::uint32_t>(token) * 0x85ebca6bU));
    return std::ldexp(1.0F, static_cast<int>(h % static_cast<unsigned>(binades + 1)) - binades / 2);
}

std::vector<double> token_sizes(std::span<const float> activation, std::int32_t k) {
    const auto values = static_cast<std::size_t>(k);
    std::vector<double> sizes(activation.size() / values, 1.0);
    in_parallel(static_cast<std::int32_t>(sizes.size()),
                static_cast<std::int64_t>(4 * activation.size()),
                [&](std::int32_t first, std::int32_t last) {
                    for (auto token = static_cast<std::size_t>(first);
                         token < static_cast<std::size_t>(last); ++token) {
                        double sum = 0.0;
                        for (const double v : activation.subspan(token * values, values)) {
                            sum += v * v;
                        }
                        if (sum > 0.0) sizes[token] = std::sqrt(sum / static_cast<double>(k));
                    }
                });
    return sizes;
}

void divide_by_token(std::span<double> outputs, std::span<const double> sizes, bool product) {
    const std::size_t rows = outputs.size() / sizes.size();
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const double size = sizes[i / rows];
        outputs[i] /= product ? size * size : size;
    }
}

quantized_weight::PackedWeight make_q4_g64_fp16_weight(std::int32_t n, std::int32_t k,
                                                       std::uint32_t seed) {
    return quantized_weight::make_patterned_weight(QType::Q4_G64_FP16, n, k, seed,
                                                   {quantized_weight::RowSplitScalePattern::Small});
}

quantized_weight::PackedWeight make_q5_g64_fp16_weight(std::int32_t n, std::int32_t k,
                                                       std::uint32_t seed) {
    return quantized_weight::make_patterned_weight(QType::Q5_G64_FP16, n, k, seed,
                                                   {quantized_weight::RowSplitScalePattern::Small});
}

quantized_weight::PackedWeight make_q6_g64_fp16_weight(std::int32_t n, std::int32_t k,
                                                       std::uint32_t seed) {
    return quantized_weight::make_patterned_weight(QType::Q6_G64_FP16, n, k, seed,
                                                   {quantized_weight::RowSplitScalePattern::Small});
}

quantized_weight::PackedWeight make_q8_g32_fp16_weight(std::int32_t n, std::int32_t k,
                                                       std::uint32_t seed) {
    return quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, n, k, seed,
                                                   {quantized_weight::RowSplitScalePattern::Small});
}

quantized_weight::PackedWeight make_nvfp4_weight(std::int32_t n, std::int32_t k,
                                                 std::uint32_t seed) {
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 3.5F;
    return quantized_weight::make_patterned_weight(QType::NVFP4, n, k, seed, options);
}

quantized_weight::PackedWeight make_fp8_weight(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    return quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, n, k, seed);
}

quantized_weight::PackedWeight make_fp8_f32_weight(std::int32_t n, std::int32_t k,
                                                   std::uint32_t seed) {
    return quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_F32, n, k, seed);
}

void cpu_linear_gemm_fp64(const float* weight, const float* activation, double* output,
                          std::int32_t n, std::int32_t k, std::int32_t t) {
    if (weight == nullptr || activation == nullptr || output == nullptr || n <= 0 || k <= 0 ||
        t <= 0) {
        throw std::invalid_argument("linear test: invalid FP64 GEMM argument");
    }

    in_parallel(n, std::int64_t{n} * k * t, [=](std::int32_t row_begin, std::int32_t row_end) {
        for (std::int32_t row = row_begin; row < row_end; ++row) {
            const float* weight_row = weight + static_cast<std::size_t>(row) * k;
            for (std::int32_t token_begin = 0; token_begin < t; token_begin += kOracleTBlock) {
                const std::int32_t active = std::min(kOracleTBlock, t - token_begin);
                std::array<double, kOracleTBlock> accumulators{};
                for (std::int32_t column = 0; column < k; ++column) {
                    const double weight_value = static_cast<double>(weight_row[column]);
                    for (std::int32_t token = 0; token < active; ++token) {
                        accumulators[static_cast<std::size_t>(token)] +=
                            weight_value *
                            static_cast<double>(
                                activation[static_cast<std::size_t>(token_begin + token) * k +
                                           column]);
                    }
                }
                for (std::int32_t token = 0; token < active; ++token) {
                    output[static_cast<std::size_t>(token_begin + token) * n + row] =
                        accumulators[static_cast<std::size_t>(token)];
                }
            }
        }
    });
}

void quantize_a8(std::vector<float>& x, std::int32_t k, int group, bool fused) {
    constexpr float kRound = 12582912.0F; // 1.5 x 2^23
    const auto g           = static_cast<std::size_t>(group);
    for (std::size_t base = 0; base + g <= x.size(); base += g) {
        if ((base % static_cast<std::size_t>(k)) + g > static_cast<std::size_t>(k)) continue;
        float amax = 0.0F;
        for (std::size_t i = 0; i < g; ++i) amax = std::max(amax, std::fabs(x[base + i]));
        const float inv   = amax > 0.0F ? 127.0F / amax : 0.0F;
        const float scale = amax / 127.0F;
        for (std::size_t i = 0; i < g; ++i) {
            const float rounded = fused ? std::fma(x[base + i], inv, kRound) - kRound
                                        : std::nearbyint(x[base + i] * inv);
            x[base + i]         = std::min(127.0F, std::max(-127.0F, rounded)) * scale;
        }
    }
}

bool cuda_available() { return !test::cuda_unavailable(); }

int run_shape(std::string_view label, ActivationCompute activation_compute,
              WeightGenerator generator, const ShapeCase& shape) {
    if (shape.invocations.empty()) {
        throw std::invalid_argument("linear test: shape has no invocations");
    }
    const auto maximum = std::max_element(
        shape.invocations.begin(), shape.invocations.end(),
        [](const Invocation& left, const Invocation& right) { return left.t < right.t; });
    if (maximum->t <= 0) {
        throw std::invalid_argument("linear test: token extent must be positive");
    }

    const std::vector<std::int32_t> oracle_rows =
        shape.comparison == Comparison::Full ? all_indices(shape.n) : sampled_indices(shape.n);
    quantized_weight::PackedWeight host_weight = generator(shape.n, shape.k, shape.seed);
    const std::vector<float> oracle_weight     = decoded_rows(host_weight, oracle_rows);
    const std::vector<std::uint16_t> activation_bits =
        make_activation(shape.k, maximum->t, shape.seed + 1U, activation_compute);

    DeviceBuffer device_activation(activation_bits.size() * sizeof(std::uint16_t));
    device_activation.copy_from_host(activation_bits.data(), device_activation.bytes);
    DeviceBuffer device_weight(host_weight.payload.size());
    device_weight.copy_from_host(host_weight.payload.data(), device_weight.bytes);
    const Weight weight = host_weight.device_weight(device_weight.p);

    // What a call's outputs are compared with: the sums with its activation and, on an FP4 path,
    // those with what the quantizer makes of it. A call too narrow for FP4 runs a 16-bit kernel.
    const auto references_of = [&](std::vector<float> activation, bool negative) {
        if (negative) {
            for (float& value : activation) value = -value;
        }
        std::vector<std::vector<double>> references;
        const auto add = [&](const std::vector<float>& x) {
            const auto columns = static_cast<std::int32_t>(x.size() / shape.k);
            const auto rows    = static_cast<std::int32_t>(oracle_rows.size());
            auto& sums = references.emplace_back(checked_elements(rows, columns, "reference"));
            cpu_linear_gemm_fp64(oracle_weight.data(), x.data(), sums.data(), rows, shape.k,
                                 columns);
        };
        add(activation);
        if (activation_compute == ActivationCompute::A4) {
            add(nvfp4_a4_activation(activation, weight.input_scale_divisor));
        }
        return references;
    };
    std::vector<std::vector<double>> full_references;
    if (shape.comparison == Comparison::Full) {
        full_references = references_of(
            materialize_activation(activation_bits, shape.k, all_indices(maximum->t)), false);
    }

    int failures = 0;
    for (const Invocation& invocation : shape.invocations) {
        const std::string case_label = std::string(label) + " [" + std::to_string(shape.n) + "," +
                                       std::to_string(shape.k) +
                                       "] T=" + std::to_string(invocation.t);
        // A Q8 call whose policy allows A8 takes the int8 tiers from 17 tokens inside a prefill
        // (q8_prefill_a8): such widths run under the prefill route profile, so the test meets
        // them, and the int8 call's activations are quantized: it meets the A8 criterion.
        const ops::ScopedPrefillRoutes prefill(weight.qtype == QType::Q8_G32_FP16 &&
                                               invocation.t >=
                                                   ops::detail::generic::kQ8PrefillA8Tokens);
        // So does an NVFP4 call of 17 tokens or more whose policy allows A8 but not its W4A4
        // (owned_prefill_w4a8): the generic W4A8 takes it on every build.
        const ActivationCompute expected =
            activation_compute == ActivationCompute::A16 &&
                    (ops::detail::generic::q8_prefill_a8(weight, invocation.policy, invocation.t) ||
                     ops::detail::generic::owned_prefill_w4a8(weight, invocation.policy,
                                                              invocation.t))
                ? ActivationCompute::A8
                : activation_compute;
        GuardedOutput output(checked_elements(shape.n, invocation.t, "guarded output"));
        Tensor input(device_activation.p, DType::BF16, {shape.k, invocation.t});
        Tensor destination(output.data(), DType::BF16, {shape.n, invocation.t});
        const std::size_t capacity = ops::linear_workspace_capacity_bytes(
            weight.qtype, shape.n, shape.k, invocation.policy, invocation.t, invocation.t);
        DeviceArena workspace(std::max<std::size_t>(capacity, 256));
        // An NVFP4 call that the shape's own kernels leave to the generic path and that may take int8
        // activations takes the ring tile where its rule or the ranking gives it: its outputs are
        // the sums of what that tile's quantizer makes of the activation. The tile needs workspace,
        // so the question names the call's.
        ops::detail::generic::CallLayout layout{
            .ldx = shape.k, .tokens = invocation.t, .rows = shape.n};
        if (invocation.call_form != CallForm::A16Convenience) {
            layout.workspace_free = workspace.capacity();
        }
        const auto decision = ops::detail::linear_decision(weight, invocation.policy, invocation.t);
        const auto taken    = ops::detail::generic::launch_answer(
                               {weight.qtype, decision.policy, shape.n, shape.k,
                                ops::detail::generic::Epilogue::Store},
                               weight, false, layout)
                               .executed;
        const bool int8_ring = weight.qtype == QType::NVFP4 &&
                               decision.claim != ops::detail::generic::RegisteredClaim::Owned &&
                               taken.family == ops::detail::generic::Family::RingMma &&
                               taken.schedule != ops::detail::generic::kRingExact;
        std::unique_ptr<DeviceContext> graph_context;
        DecodeGraphDefinition graph_definition;
        DecodeGraphExecutable graph;
        if (invocation.graph_replay) graph_context = std::make_unique<DeviceContext>();
        const cudaStream_t stream = graph_context ? graph_context->stream : nullptr;
        const auto launch         = [&] {
            if (invocation.call_form == CallForm::A16Convenience) {
                ops::linear(input, weight, destination, stream);
            } else {
                ops::linear(input, weight, destination, invocation.policy, workspace, stream);
            }
        };
        try {
            if (invocation.graph_replay) {
                cuda_check(cudaDeviceSynchronize(), "finish input initialization before capture");
                graph_definition.capture(stream, launch);
                graph.instantiate(graph_definition);
            }
            for (int replay = 0; replay < (invocation.graph_replay ? 2 : 1); ++replay) {
                if (replay == 1) {
                    // BF16 negation is exact. Evaluate the same FP64 oracle using -X below.
                    auto negative = activation_bits;
                    for (auto& bits : negative) bits ^= 0x8000;
                    device_activation.copy_from_host(negative.data(), device_activation.bytes);
                }
                output.poison();
                cuda_check(cudaDeviceSynchronize(), "finish poisoning before replay");
                if (invocation.graph_replay)
                    graph.launch(stream);
                else
                    launch();
                cuda_check(cudaStreamSynchronize(stream), "synchronize linear");
                if (workspace.peak_used() > capacity || workspace.used() != 0) {
                    std::cerr << case_label << ": workspace query/scope mismatch\n";
                    ++failures;
                }

                failures += output.verify_guards(case_label);
                const std::vector<std::int32_t> columns = shape.comparison == Comparison::Full
                                                              ? all_indices(invocation.t)
                                                              : sampled_indices(invocation.t);
                OutputRead actual = read_output(output.data(), shape.n, invocation.t, oracle_rows,
                                                columns, case_label);
                failures += actual.failures;
                std::vector<float> activation =
                    materialize_activation(activation_bits, shape.k, columns);
                const std::vector<double> sizes = token_sizes(activation, shape.k);
                if (int8_ring) quantize_a8(activation, shape.k, 32, true);
                std::vector<std::vector<double>> references =
                    shape.comparison == Comparison::Full && !int8_ring
                        ? full_references
                        : references_of(std::move(activation), replay == 1);
                if (shape.comparison == Comparison::Full && !int8_ring && replay == 1) {
                    for (auto& reference : references) {
                        for (double& value : reference) value = -value;
                    }
                }
                failures += compare_output(case_label, std::move(actual.selected),
                                           std::move(references), sizes, expected);
                if (replay == 1) {
                    std::vector<std::uint16_t> after(activation_bits.size());
                    device_activation.copy_to_host(after.data(), device_activation.bytes);
                    for (std::size_t i = 0; i < after.size(); ++i) {
                        if (after[i] != (activation_bits[i] ^ 0x8000)) {
                            std::cerr << case_label << ": modified graph activation input\n";
                            ++failures;
                            break;
                        }
                    }
                    device_activation.copy_from_host(activation_bits.data(),
                                                     device_activation.bytes);
                }
            }
        } catch (const std::exception& error) {
            std::cerr << case_label << ": unexpected exception: " << error.what() << '\n';
            ++failures;
        }
    }

    if (shape.verify_input_preservation) {
        std::vector<std::uint16_t> activation_after(activation_bits.size());
        device_activation.copy_to_host(activation_after.data(), device_activation.bytes);
        if (activation_after != activation_bits) {
            std::cerr << label << ": linear modified its activation input\n";
            ++failures;
        }
        std::vector<std::uint8_t> weight_after(host_weight.payload.size());
        device_weight.copy_to_host(weight_after.data(), device_weight.bytes);
        if (weight_after != host_weight.payload) {
            std::cerr << label << ": linear modified its persistent weight\n";
            ++failures;
        }
    }
    return failures;
}

int verify_workspace_envelopes(QType qtype, std::int32_t n, std::int32_t k) {
    int failures = 0;
    for (auto policy :
         {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8, ops::LinearPolicy::AllowA4}) {
        for (auto [first, last] : {std::pair{1, 4}, std::pair{2, 4}, std::pair{1, 128},
                                   std::pair{9, 25}, std::pair{24, 129}}) {
            const auto capacity =
                ops::linear_workspace_capacity_bytes(qtype, n, k, policy, first, last);
            for (int t = first; t <= last; ++t) {
                const auto point = ops::linear_workspace_capacity_bytes(qtype, n, k, policy, t, t);
                if (point > capacity) {
                    std::cerr << "Linear workspace interval [" << first << ',' << last
                              << "] cannot cover T=" << t << " for [" << n << ',' << k << "]\n";
                    ++failures;
                    break;
                }
            }
        }
    }
    return failures;
}

ReductionCriterion linear_criterion(ActivationCompute activation_compute) {
    return tolerance_for(activation_compute);
}

std::vector<std::uint16_t> make_linear_activation(std::int32_t k, std::int32_t t,
                                                  std::uint32_t seed,
                                                  ActivationCompute activation_compute) {
    return make_activation(k, t, seed, activation_compute);
}

} // namespace ninferno::test::linear
