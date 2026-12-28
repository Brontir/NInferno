#include "ninferno/ops/rmsnorm_rope.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/rope.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr int kHeadDim         = 128;
constexpr int kQueryHeads      = 32;
constexpr int kKeyHeads        = 8;
constexpr double kEpsilon      = 1.0e-6;
constexpr double kTheta        = 1.0e7;
constexpr double kRelativeL2   = 1.85e-3;
constexpr double kPairRelative = 6.9e-3;

// Text profile: wider head, narrower rotation, out of place.
constexpr int kTextHeadDim   = 256;
constexpr int kTextRotaryDim = 64;
// The text profile normalizes over twice as many channels, so its FP32 reduction sits further
// from the FP64 oracle than the D128 profile does. Both limits are the measured worst case over
// the cases below with margin (relative L2 1.99e-3, pair ratio 1.17e-2). They are properties of
// this route rather than of the fusion: the fused result is bit-identical to
// rmsnorm -> rmsnorm -> rope, which the same limits therefore have to admit, and the test checks
// that equality separately.
constexpr double kTextRelativeL2   = 2.5e-3;
constexpr double kTextPairRelative = 1.4e-2;

struct OracleResult {
    std::vector<double> output;
    std::vector<double> pair_scale;
};

std::size_t dense_index(int heads, int token, int head, int dim) {
    return (static_cast<std::size_t>(token) * heads + head) * kHeadDim + dim;
}

std::vector<float> make_bf16_values(std::size_t count, std::uint32_t seed, float low, float high) {
    std::vector<float> values(count);
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(low, high);
    for (float& value : values) { value = bf16_to_f32(f32_to_bf16(distribution(generator))); }
    return values;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(),
                   [](float value) { return f32_to_bf16(value); });
    return bits;
}

std::vector<std::int32_t> make_positions(int tokens, int first_position) {
    std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens));
    for (int token = 0; token < tokens; ++token) {
        positions[static_cast<std::size_t>(token)] = first_position + token;
    }
    return positions;
}

// Independent FP64 oracle for the complete public formula. It does not call either standalone Op
// or reproduce the production warp reduction, coefficient table, or range reduction.
OracleResult fused_oracle(const std::vector<float>& input, const std::vector<float>& weight,
                          const std::vector<std::int32_t>& positions, int heads) {
    const int tokens = static_cast<int>(positions.size());
    OracleResult result{
        .output     = std::vector<double>(input.size()),
        .pair_scale = std::vector<double>(input.size()),
    };
    std::vector<double> normalized(kHeadDim);
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            double sum_squares = 0.0;
            for (int dim = 0; dim < kHeadDim; ++dim) {
                const double value = input[dense_index(heads, token, head, dim)];
                sum_squares += value * value;
            }
            const double inverse =
                1.0 / std::sqrt(sum_squares / static_cast<double>(kHeadDim) + kEpsilon);
            for (int dim = 0; dim < kHeadDim; ++dim) {
                normalized[static_cast<std::size_t>(dim)] =
                    static_cast<double>(input[dense_index(heads, token, head, dim)]) * inverse *
                    static_cast<double>(weight[static_cast<std::size_t>(dim)]);
            }
            for (int pair = 0; pair < kHeadDim / 2; ++pair) {
                const double exponent = -2.0 * static_cast<double>(pair) / kHeadDim;
                const double phase =
                    static_cast<double>(positions[static_cast<std::size_t>(token)]) *
                    std::pow(kTheta, exponent);
                const double cosine = std::cos(phase);
                const double sine   = std::sin(phase);
                const double first  = normalized[static_cast<std::size_t>(pair)];
                const double second = normalized[static_cast<std::size_t>(pair + kHeadDim / 2)];
                const double scale  = std::hypot(first, second);
                const std::size_t first_index = dense_index(heads, token, head, pair);
                const std::size_t second_index =
                    dense_index(heads, token, head, pair + kHeadDim / 2);
                result.output[first_index]      = first * cosine - second * sine;
                result.output[second_index]     = second * cosine + first * sine;
                result.pair_scale[first_index]  = scale;
                result.pair_scale[second_index] = scale;
            }
        }
    }
    return result;
}

int verify_profile(const std::string& label, const std::vector<double>& got,
                   const OracleResult& expected, double pair_relative = kPairRelative,
                   double relative_l2_limit = kRelativeL2) {
    if (got.size() != expected.output.size() || got.size() != expected.pair_scale.size()) {
        std::cerr << label << ": result size mismatch\n";
        return 1;
    }
    double error_square_sum     = 0.0;
    double reference_square_sum = 0.0;
    double maximum_ratio        = 0.0;
    int violations              = 0;
    for (std::size_t index = 0; index < got.size(); ++index) {
        if (!std::isfinite(got[index]) || !std::isfinite(expected.output[index])) {
            std::cerr << label << ": non-finite value at index " << index << '\n';
            return 1;
        }
        const double error = std::abs(got[index] - expected.output[index]);
        const double scale = expected.pair_scale[index];
        const double limit = pair_relative * scale;
        const double ratio = limit == 0.0
                                 ? (error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
                                 : error / limit;
        maximum_ratio      = std::max(maximum_ratio, ratio);
        if (error > limit) {
            ++violations;
            if (violations == 1) {
                std::cerr << label << ": pair-scaled mismatch at index " << index
                          << " error=" << error << " scale=" << scale << '\n';
            }
        }
        error_square_sum += error * error;
        reference_square_sum += expected.output[index] * expected.output[index];
    }
    const double relative_l2 = std::sqrt(error_square_sum / reference_square_sum);
    if (relative_l2 > relative_l2_limit) {
        std::cerr << label << ": relative L2=" << relative_l2 << " exceeds " << relative_l2_limit
                  << '\n';
        ++violations;
    }
    if (error_stats_enabled()) {
        std::cout << "OP_ERROR_STATS kind=rmsnorm_rope count=" << got.size()
                  << " relative_l2=" << relative_l2 << " max_pair_limit_ratio=" << maximum_ratio
                  << " case=" << label << '\n';
    }
    if (violations != 0) {
        std::cerr << label << ": " << violations << " numerical violations\n";
        return 1;
    }
    return 0;
}

template <class Launch, class Reset>
void execute(Launch launch, Reset reset, bool graph) {
    if (!graph) {
        launch(nullptr);
        cuda_synchronize();
        return;
    }
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, [&] { launch(stream); });
        executable.instantiate(definition);
        for (int i = 0; i < 2; ++i) {
            reset(stream);
            executable.launch(stream);
            cuda_check(cudaStreamSynchronize(stream), "graph replay synchronize");
        }
    }
    cuda_check(cudaStreamDestroy(stream), "destroy stream");
}

int run_pair_case(int width, int batch, int first_position, std::uint32_t seed, bool graph = false,
                  int query_heads = kQueryHeads, int key_heads = kKeyHeads) {
    const int tokens              = width * batch;
    const std::size_t q_count     = static_cast<std::size_t>(kHeadDim) * query_heads * tokens;
    const std::size_t k_count     = static_cast<std::size_t>(kHeadDim) * key_heads * tokens;
    const auto q                  = make_bf16_values(q_count, seed, -4.0F, 4.0F);
    const auto k                  = make_bf16_values(k_count, seed + 1U, -4.0F, 4.0F);
    const auto q_weight           = make_bf16_values(kHeadDim, seed + 2U, 0.25F, 1.75F);
    const auto k_weight           = make_bf16_values(kHeadDim, seed + 3U, 0.25F, 1.75F);
    const auto positions          = make_positions(tokens, first_position);
    const OracleResult q_expected = fused_oracle(q, q_weight, positions, query_heads);
    const OracleResult k_expected = fused_oracle(k, k_weight, positions, key_heads);
    const auto q_bits             = bf16_bits(q);
    const auto k_bits             = bf16_bits(k);
    const auto q_weight_bits      = bf16_bits(q_weight);
    const auto k_weight_bits      = bf16_bits(k_weight);

    GuardedDeviceBuffer q_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_device(k_count * sizeof(std::uint16_t));
    q_device.copy_from_host(q_bits.data(), q_device.bytes());
    k_device.copy_from_host(k_bits.data(), k_device.bytes());
    DeviceBuffer q_weight_device = to_device(q_weight_bits);
    DeviceBuffer k_weight_device = to_device(k_weight_bits);
    DeviceBuffer position_device = to_device(positions);
    Tensor q_tensor(q_device.data(), DType::BF16, {kHeadDim, query_heads, width, batch});
    Tensor k_tensor(k_device.data(), DType::BF16, {kHeadDim, key_heads, width, batch});
    Tensor q_weight_tensor(q_weight_device.p, DType::BF16, {kHeadDim});
    Tensor k_weight_tensor(k_weight_device.p, DType::BF16, {kHeadDim});
    Tensor position_tensor(position_device.p, DType::I32, {width, batch});
    execute(
        [&](cudaStream_t stream) {
            ops::rmsnorm_rope(position_tensor, q_weight_tensor, k_weight_tensor, q_tensor, k_tensor,
                              stream);
        },
        [&](cudaStream_t stream) {
            cuda_check(cudaMemcpyAsync(q_device.data(), q_bits.data(), q_device.bytes(),
                                       cudaMemcpyHostToDevice, stream),
                       "reset q");
            cuda_check(cudaMemcpyAsync(k_device.data(), k_bits.data(), k_device.bytes(),
                                       cudaMemcpyHostToDevice, stream),
                       "reset k");
        },
        graph);

    const std::string label = "rmsnorm_rope pair " + std::to_string(query_heads) + "/" +
                              std::to_string(key_heads) + " W=" + std::to_string(width) +
                              " graph=" + std::to_string(graph) + " B=" + std::to_string(batch) +
                              " P=" + std::to_string(first_position);
    int failures =
        verify_profile(label + " q", from_device_bf16(q_device.data(), q_count), q_expected);
    failures +=
        verify_profile(label + " k", from_device_bf16(k_device.data(), k_count), k_expected);
    failures += q_device.verify_guards(label + " q guards");
    failures += k_device.verify_guards(label + " k guards");
    failures +=
        verify_exact((label + " positions").c_str(),
                     from_device<std::int32_t>(position_device, positions.size()), positions);
    failures += verify_exact((label + " q weight").c_str(),
                             from_device<std::uint16_t>(q_weight_device, q_weight_bits.size()),
                             q_weight_bits);
    failures += verify_exact((label + " k weight").c_str(),
                             from_device<std::uint16_t>(k_weight_device, k_weight_bits.size()),
                             k_weight_bits);
    return failures;
}

// A pair geometry outside {32/8, 16/2} is refused before any launch.
int expect_pair_refused(int query_heads, int key_heads) {
    constexpr int kWidth = 4;
    DeviceBuffer q_device(static_cast<std::size_t>(kHeadDim) * query_heads * kWidth * 2);
    DeviceBuffer k_device(static_cast<std::size_t>(kHeadDim) * key_heads * kWidth * 2);
    DeviceBuffer weight_device(static_cast<std::size_t>(kHeadDim) * 2 * 2);
    DeviceBuffer position_device(kWidth * sizeof(std::int32_t));
    Tensor q(q_device.p, DType::BF16, {kHeadDim, query_heads, kWidth, 1});
    Tensor k(k_device.p, DType::BF16, {kHeadDim, key_heads, kWidth, 1});
    Tensor q_weight(weight_device.p, DType::BF16, {kHeadDim});
    Tensor k_weight(static_cast<std::uint16_t*>(weight_device.p) + kHeadDim, DType::BF16,
                    {kHeadDim});
    Tensor positions(position_device.p, DType::I32, {kWidth, 1});
    try {
        ops::rmsnorm_rope(positions, q_weight, k_weight, q, k, nullptr);
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << "rmsnorm_rope pair " << query_heads << "/" << key_heads << " was not refused"
              << std::endl;
    return 1;
}

int run_single_case(int tokens, int first_position, std::uint32_t seed, bool graph = false) {
    const std::size_t count     = static_cast<std::size_t>(kHeadDim) * kKeyHeads * tokens;
    const auto input            = make_bf16_values(count, seed, -4.0F, 4.0F);
    const auto weight           = make_bf16_values(kHeadDim, seed + 1U, 0.25F, 1.75F);
    const auto positions        = make_positions(tokens, first_position);
    const OracleResult expected = fused_oracle(input, weight, positions, kKeyHeads);
    const auto input_bits       = bf16_bits(input);
    const auto weight_bits      = bf16_bits(weight);

    GuardedDeviceBuffer input_device(count * sizeof(std::uint16_t));
    input_device.copy_from_host(input_bits.data(), input_device.bytes());
    DeviceBuffer weight_device   = to_device(weight_bits);
    DeviceBuffer position_device = to_device(positions);
    Tensor input_tensor(input_device.data(), DType::BF16, {kHeadDim, kKeyHeads, tokens});
    Tensor weight_tensor(weight_device.p, DType::BF16, {kHeadDim});
    Tensor position_tensor(position_device.p, DType::I32, {tokens});
    execute(
        [&](cudaStream_t stream) {
            ops::rmsnorm_rope(position_tensor, weight_tensor, input_tensor, stream);
        },
        [&](cudaStream_t stream) {
            cuda_check(cudaMemcpyAsync(input_device.data(), input_bits.data(), input_device.bytes(),
                                       cudaMemcpyHostToDevice, stream),
                       "reset K");
        },
        graph);

    const std::string label = "rmsnorm_rope single graph=" + std::to_string(graph) +
                              " T=" + std::to_string(tokens) +
                              " P=" + std::to_string(first_position);
    int failures = verify_profile(label, from_device_bf16(input_device.data(), count), expected);
    failures += input_device.verify_guards(label + " guards");
    failures +=
        verify_exact((label + " positions").c_str(),
                     from_device<std::int32_t>(position_device, positions.size()), positions);
    failures +=
        verify_exact((label + " weight").c_str(),
                     from_device<std::uint16_t>(weight_device, weight_bits.size()), weight_bits);
    return failures;
}

std::size_t text_index(int heads, int token, int head, int dim) {
    return (static_cast<std::size_t>(token) * heads + head) * kTextHeadDim + dim;
}

// Independent FP64 oracle for the text formula: RMSNorm over 256 channels, split-half rotation
// over the first 64 channels, pass-through for the remaining 192.
OracleResult text_oracle(const std::vector<float>& input, const std::vector<float>& weight,
                         const std::vector<std::int32_t>& positions, int heads) {
    const int tokens = static_cast<int>(positions.size());
    OracleResult result{
        .output     = std::vector<double>(input.size()),
        .pair_scale = std::vector<double>(input.size()),
    };
    std::vector<double> normalized(kTextHeadDim);
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            double sum_squares = 0.0;
            for (int dim = 0; dim < kTextHeadDim; ++dim) {
                const double value = input[text_index(heads, token, head, dim)];
                sum_squares += value * value;
            }
            const double inverse =
                1.0 / std::sqrt(sum_squares / static_cast<double>(kTextHeadDim) + kEpsilon);
            for (int dim = 0; dim < kTextHeadDim; ++dim) {
                // Offset epilogue: the stored weight is a delta around one.
                normalized[static_cast<std::size_t>(dim)] =
                    static_cast<double>(input[text_index(heads, token, head, dim)]) * inverse *
                    (static_cast<double>(weight[static_cast<std::size_t>(dim)]) + 1.0);
            }
            for (int dim = kTextRotaryDim; dim < kTextHeadDim; ++dim) {
                const std::size_t index  = text_index(heads, token, head, dim);
                const double value       = normalized[static_cast<std::size_t>(dim)];
                result.output[index]     = value;
                result.pair_scale[index] = std::abs(value);
            }
            for (int pair = 0; pair < kTextRotaryDim / 2; ++pair) {
                const double exponent = -2.0 * static_cast<double>(pair) / kTextRotaryDim;
                const double phase =
                    static_cast<double>(positions[static_cast<std::size_t>(token)]) *
                    std::pow(kTheta, exponent);
                const double cosine = std::cos(phase);
                const double sine   = std::sin(phase);
                const double first  = normalized[static_cast<std::size_t>(pair)];
                const double second =
                    normalized[static_cast<std::size_t>(pair + kTextRotaryDim / 2)];
                const double scale            = std::hypot(first, second);
                const std::size_t first_index = text_index(heads, token, head, pair);
                const std::size_t second_index =
                    text_index(heads, token, head, pair + kTextRotaryDim / 2);
                result.output[first_index]      = first * cosine - second * sine;
                result.output[second_index]     = second * cosine + first * sine;
                result.pair_scale[first_index]  = scale;
                result.pair_scale[second_index] = scale;
            }
        }
    }
    return result;
}

// One text case, with two independent verdicts on the same inputs:
//   (a) the FP64 oracle, which says the Op computes the documented formula;
//   (b) bit equality against rmsnorm -> rmsnorm -> rope, which says it computes it the same way
//       the three calls it replaces do. (b) is the property a caller relies on when it swaps one
//       for the other, and no tolerance can stand in for it.
int run_text_case(int query_heads, int key_heads, int tokens, int first_position,
                  std::uint32_t seed, bool graph = false) {
    const std::size_t q_count     = static_cast<std::size_t>(kTextHeadDim) * query_heads * tokens;
    const std::size_t k_count     = static_cast<std::size_t>(kTextHeadDim) * key_heads * tokens;
    const auto q                  = make_bf16_values(q_count, seed, -4.0F, 4.0F);
    const auto k                  = make_bf16_values(k_count, seed + 1U, -4.0F, 4.0F);
    const auto q_weight           = make_bf16_values(kTextHeadDim, seed + 2U, 0.25F, 1.75F);
    const auto k_weight           = make_bf16_values(kTextHeadDim, seed + 3U, 0.25F, 1.75F);
    const auto positions          = make_positions(tokens, first_position);
    const OracleResult q_expected = text_oracle(q, q_weight, positions, query_heads);
    const OracleResult k_expected = text_oracle(k, k_weight, positions, key_heads);
    const auto q_bits             = bf16_bits(q);
    const auto k_bits             = bf16_bits(k);
    const auto q_weight_bits      = bf16_bits(q_weight);
    const auto k_weight_bits      = bf16_bits(k_weight);

    DeviceBuffer q_in_device     = to_device(q_bits);
    DeviceBuffer k_in_device     = to_device(k_bits);
    DeviceBuffer q_weight_device = to_device(q_weight_bits);
    DeviceBuffer k_weight_device = to_device(k_weight_bits);
    DeviceBuffer position_device = to_device(positions);
    GuardedDeviceBuffer q_out_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_out_device(k_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer q_split_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_split_device(k_count * sizeof(std::uint16_t));

    Tensor q_in(q_in_device.p, DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_in(k_in_device.p, DType::BF16, {kTextHeadDim, key_heads, tokens});
    Tensor q_weight_tensor(q_weight_device.p, DType::BF16, {kTextHeadDim});
    Tensor k_weight_tensor(k_weight_device.p, DType::BF16, {kTextHeadDim});
    Tensor position_tensor(position_device.p, DType::I32, {tokens});
    Tensor q_out(q_out_device.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_out(k_out_device.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});
    Tensor q_split(q_split_device.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_split(k_split_device.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});

    execute(
        [&](cudaStream_t stream) {
            ops::rmsnorm_rope(position_tensor, q_weight_tensor, k_weight_tensor, q_in, k_in, q_out,
                              k_out, stream);
        },
        [](cudaStream_t) {}, graph);

    // The route this replaces, on the same inputs.
    ops::rmsnorm(q_in, q_weight_tensor, static_cast<float>(kEpsilon), true, q_split, nullptr);
    ops::rmsnorm(k_in, k_weight_tensor, static_cast<float>(kEpsilon), true, k_split, nullptr);
    ops::rope(position_tensor, kTextRotaryDim, static_cast<float>(kTheta), q_split, k_split,
              DeviceContext().execution_view().on_stream(nullptr));
    cuda_synchronize();

    const std::string label = "rmsnorm_rope text Q=" + std::to_string(query_heads) +
                              " K=" + std::to_string(key_heads) +
                              " graph=" + std::to_string(graph) + " T=" + std::to_string(tokens) +
                              " P=" + std::to_string(first_position);
    int failures = verify_profile(label + " q", from_device_bf16(q_out_device.data(), q_count),
                                  q_expected, kTextPairRelative, kTextRelativeL2);
    failures += verify_profile(label + " k", from_device_bf16(k_out_device.data(), k_count),
                               k_expected, kTextPairRelative, kTextRelativeL2);
    failures += verify_exact((label + " q equals split route").c_str(),
                             from_device<std::uint16_t>(q_out_device.data(), q_count),
                             from_device<std::uint16_t>(q_split_device.data(), q_count));
    failures += verify_exact((label + " k equals split route").c_str(),
                             from_device<std::uint16_t>(k_out_device.data(), k_count),
                             from_device<std::uint16_t>(k_split_device.data(), k_count));
    failures += q_out_device.verify_guards(label + " q guards");
    failures += k_out_device.verify_guards(label + " k guards");
    failures += verify_exact((label + " q input unchanged").c_str(),
                             from_device<std::uint16_t>(q_in_device, q_bits.size()), q_bits);
    failures += verify_exact((label + " k input unchanged").c_str(),
                             from_device<std::uint16_t>(k_in_device, k_bits.size()), k_bits);
    failures +=
        verify_exact((label + " positions").c_str(),
                     from_device<std::int32_t>(position_device, positions.size()), positions);
    if (tokens <= 256) {
        const auto q_width = q_count / tokens, k_width = k_count / tokens;
        const auto half = q_width + k_width;
        std::vector<std::uint16_t> packed(2 * (q_count + k_count));
        auto gates = q_bits, values = k_bits;
        for (auto& x : gates) x ^= 0x5a5a;
        for (auto& x : values) x ^= 0xa55a;
        for (int t = 0; t < tokens; ++t) {
            auto* p = packed.data() + 2 * t * half;
            std::copy_n(q_bits.data() + t * q_width, q_width, p);
            std::copy_n(k_bits.data() + t * k_width, k_width, p + q_width);
            std::copy_n(gates.data() + t * q_width, q_width, p + half);
            std::copy_n(values.data() + t * k_width, k_width, p + half + q_width);
        }
        auto input = to_device(packed);
        GuardedDeviceBuffer gate_buffer(2 * q_count), value_buffer(2 * k_count);
        Tensor projection(input.p, DType::BF16, {int(2 * half), tokens});
        Tensor gate(gate_buffer.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
        Tensor value(value_buffer.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});
        if (ops::try_mtp_unpack_rope(position_tensor, q_weight_tensor, k_weight_tensor, projection,
                                     q_split, k_split, q_split, value, nullptr))
            return 1;
        q_split_device.fill(0xcd);
        k_split_device.fill(0xcd);
        execute(
            [&](cudaStream_t stream) {
                if (!ops::try_mtp_unpack_rope(position_tensor, q_weight_tensor, k_weight_tensor,
                                              projection, q_split, k_split, gate, value, stream)) {
                    throw std::runtime_error("MTP packed text path rejected a registered case");
                }
            },
            [](cudaStream_t) {}, graph);
        cuda_synchronize();
        failures += verify_exact((label + " MTP Q").c_str(),
                                 from_device<std::uint16_t>(q_split_device.data(), q_count),
                                 from_device<std::uint16_t>(q_out_device.data(), q_count));
        failures += verify_exact((label + " MTP K").c_str(),
                                 from_device<std::uint16_t>(k_split_device.data(), k_count),
                                 from_device<std::uint16_t>(k_out_device.data(), k_count));
        failures += verify_exact((label + " MTP gate").c_str(),
                                 from_device<std::uint16_t>(gate_buffer.data(), q_count), gates);
        failures += verify_exact((label + " MTP V").c_str(),
                                 from_device<std::uint16_t>(value_buffer.data(), k_count), values);
        failures += gate_buffer.verify_guards(label + " MTP gate");
        failures += value_buffer.verify_guards(label + " MTP V");
        failures += q_split_device.verify_guards(label + " MTP Q");
        failures += k_split_device.verify_guards(label + " MTP K");
    }

    return failures;
}

int run_mtp_plane_case(int heads, int tokens, int axes) {
    const auto n          = std::size_t(kTextHeadDim) * heads * tokens;
    const auto input_bits = bf16_bits(make_bf16_values(n, 0x7654U + heads + axes, -4.0f, 4.0f));
    const auto gain_bits  = bf16_bits(make_bf16_values(kTextHeadDim, 0x7653U, -2.0f, 2.0f));
    std::vector<std::int32_t> pos(axes * tokens);
    for (int i = 0; i < axes * tokens; ++i) pos[i] = (i * 7193 + 472) % 999983;
    auto input = to_device(input_bits), gain = to_device(gain_bits), positions = to_device(pos);
    GuardedDeviceBuffer result(2 * n), reference(2 * n);
    Tensor x(input.p, DType::BF16, {kTextHeadDim, heads, tokens});
    Tensor w(gain.p, DType::BF16, {kTextHeadDim});
    Tensor p(positions.p, DType::I32, {tokens, axes});
    Tensor out(result.data(), DType::BF16, {kTextHeadDim, heads, tokens});
    Tensor ref(reference.data(), DType::BF16, {kTextHeadDim, heads, tokens});
    if (ops::try_mtp_plane_rope(p, w, x, x, nullptr)) return 1;
    ops::rmsnorm(x, w, static_cast<float>(kEpsilon), true, ref, nullptr);
    ops::rope(p, kTextRotaryDim, static_cast<float>(kTheta), ref,
              DeviceContext().execution_view().on_stream(nullptr));
    cuda_synchronize();
    execute(
        [&](cudaStream_t stream) {
            if (!ops::try_mtp_plane_rope(p, w, x, out, stream))
                throw std::runtime_error("MTP plane rejected expected shape");
        },
        [](cudaStream_t) {}, tokens == 1);
    cuda_synchronize();
    const auto label = "MTP one-plane heads=" + std::to_string(heads) +
                       " T=" + std::to_string(tokens) + " axes=" + std::to_string(axes);
    return verify_exact(label.c_str(), from_device<std::uint16_t>(result.data(), n),
                        from_device<std::uint16_t>(reference.data(), n)) +
           result.verify_guards(label + " guards");
}

int run_mtp_kv_case(int heads, int tokens, int axes) {
    const int width = 256 * heads, query = 256 * (heads == 2 ? 16 : 24), rows = 2 * (query + width);
    const auto n         = std::size_t(width) * tokens;
    const auto key_bits  = bf16_bits(make_bf16_values(n, 0x7654U + heads + axes, -4.0f, 4.0f));
    const auto gain_bits = bf16_bits(make_bf16_values(256, 0x7653U, -2.0f, 2.0f));
    auto value_bits      = key_bits;
    for (auto& x : value_bits) x ^= 0x5a5a;
    std::vector<std::uint16_t> packed(std::size_t(rows) * tokens, 0x7fff);
    for (int t = 0; t < tokens; ++t) {
        std::copy_n(key_bits.data() + t * width, width, packed.data() + t * rows + query);
        std::copy_n(value_bits.data() + t * width, width, packed.data() + (t + 1) * rows - width);
    }
    std::vector<std::int32_t> pos(axes * tokens);
    for (int i = 0; i < axes * tokens; ++i) pos[i] = (i * 7193 + 472) % 999983;
    auto input = to_device(packed), keys = to_device(key_bits), gain = to_device(gain_bits),
         positions = to_device(pos);
    GuardedDeviceBuffer result(2 * n), reference(2 * n), value(2 * n);
    Tensor parent(input.p, DType::BF16, {rows, tokens});
    Tensor x(keys.p, DType::BF16, {256, heads, tokens});
    Tensor w(gain.p, DType::BF16, {256});
    Tensor p(positions.p, DType::I32, {tokens, axes});
    Tensor out(result.data(), DType::BF16, {256, heads, tokens});
    Tensor v(value.data(), DType::BF16, {256, heads, tokens});
    Tensor ref(reference.data(), DType::BF16, {256, heads, tokens});
    // Aliases must fail before either output is written, including
    // partial overlap with the packed input and between both outputs.
    const auto rejects = [&](Tensor key, Tensor val) {
        try {
            (void)ops::try_mtp_unpack_kv(p, w, parent, key, val, nullptr);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    Tensor inside(static_cast<std::uint16_t*>(input.p) + 4, DType::BF16, {256, heads, tokens});
    Tensor partial(static_cast<std::uint16_t*>(out.data) + 4, DType::BF16, {256, heads, tokens});
    if (!rejects(out, out) || !rejects(out, partial) || !rejects(inside, v) ||
        !rejects(out, inside))
        return 1;
    Tensor shifted(static_cast<std::uint16_t*>(v.data) + 1, DType::BF16, {256, heads, tokens});
    if (ops::try_mtp_unpack_kv(p, w, parent, out, shifted, nullptr)) return 1;
    if (!ops::try_mtp_plane_rope(p, w, x, ref, nullptr)) return 1;
    cuda_synchronize();
    execute(
        [&](cudaStream_t stream) {
            if (!ops::try_mtp_unpack_kv(p, w, parent, out, v, stream))
                throw std::runtime_error("MTP KV rejected expected shape");
        },
        [](cudaStream_t) {}, tokens == 17);
    cuda_synchronize();
    const auto label = "MTP KV heads=" + std::to_string(heads) + " T=" + std::to_string(tokens) +
                       " axes=" + std::to_string(axes);
    return verify_exact(label.c_str(), from_device<std::uint16_t>(result.data(), n),
                        from_device<std::uint16_t>(reference.data(), n)) +
           verify_exact((label + " V").c_str(), from_device<std::uint16_t>(value.data(), n),
                        value_bits) +
           result.verify_guards(label + " guards") + value.verify_guards(label + " V guards");
}

// A prefill chunk may be any positive multiple of 128, so the Op has to take widths far past the
// ones the oracle can afford to check. Here the reference is the split route only: the FP64 oracle
// already covers the arithmetic at the widths above, and what is at stake here is dispatch.
int run_text_wide_case(int query_heads, int key_heads, int tokens, std::uint32_t seed) {
    const std::size_t q_count = static_cast<std::size_t>(kTextHeadDim) * query_heads * tokens;
    const std::size_t k_count = static_cast<std::size_t>(kTextHeadDim) * key_heads * tokens;
    const auto q_bits         = bf16_bits(make_bf16_values(q_count, seed, -4.0F, 4.0F));
    const auto k_bits         = bf16_bits(make_bf16_values(k_count, seed + 1U, -4.0F, 4.0F));
    const auto q_weight_bits  = bf16_bits(make_bf16_values(kTextHeadDim, seed + 2U, 0.25F, 1.75F));
    const auto k_weight_bits  = bf16_bits(make_bf16_values(kTextHeadDim, seed + 3U, 0.25F, 1.75F));
    const auto positions      = make_positions(tokens, 0);

    DeviceBuffer q_in_device     = to_device(q_bits);
    DeviceBuffer k_in_device     = to_device(k_bits);
    DeviceBuffer q_weight_device = to_device(q_weight_bits);
    DeviceBuffer k_weight_device = to_device(k_weight_bits);
    DeviceBuffer position_device = to_device(positions);
    GuardedDeviceBuffer q_out_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_out_device(k_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer q_split_device(q_count * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_split_device(k_count * sizeof(std::uint16_t));

    Tensor q_in(q_in_device.p, DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_in(k_in_device.p, DType::BF16, {kTextHeadDim, key_heads, tokens});
    Tensor q_weight_tensor(q_weight_device.p, DType::BF16, {kTextHeadDim});
    Tensor k_weight_tensor(k_weight_device.p, DType::BF16, {kTextHeadDim});
    Tensor position_tensor(position_device.p, DType::I32, {tokens});
    Tensor q_out(q_out_device.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_out(k_out_device.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});
    Tensor q_split(q_split_device.data(), DType::BF16, {kTextHeadDim, query_heads, tokens});
    Tensor k_split(k_split_device.data(), DType::BF16, {kTextHeadDim, key_heads, tokens});

    ops::rmsnorm_rope(position_tensor, q_weight_tensor, k_weight_tensor, q_in, k_in, q_out, k_out,
                      nullptr);
    ops::rmsnorm(q_in, q_weight_tensor, static_cast<float>(kEpsilon), true, q_split, nullptr);
    ops::rmsnorm(k_in, k_weight_tensor, static_cast<float>(kEpsilon), true, k_split, nullptr);
    ops::rope(position_tensor, kTextRotaryDim, static_cast<float>(kTheta), q_split, k_split,
              DeviceContext().execution_view().on_stream(nullptr));
    cuda_synchronize();

    const std::string label =
        "rmsnorm_rope text wide Q=" + std::to_string(query_heads) + " T=" + std::to_string(tokens);
    int failures = verify_exact((label + " q equals split route").c_str(),
                                from_device<std::uint16_t>(q_out_device.data(), q_count),
                                from_device<std::uint16_t>(q_split_device.data(), q_count));
    failures += verify_exact((label + " k equals split route").c_str(),
                             from_device<std::uint16_t>(k_out_device.data(), k_count),
                             from_device<std::uint16_t>(k_split_device.data(), k_count));
    failures += q_out_device.verify_guards((label + " q guards").c_str());
    failures += k_out_device.verify_guards((label + " k guards").c_str());
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "rmsnorm_rope: SKIP (CUDA unavailable)\n";
        return 77;
    }

    int failures = 0;
    for (int width = 2; width <= 16; ++width)
        for (int batch = 1; batch <= 8; ++batch)
            failures += run_pair_case(width, batch, width == 2 && batch == 1 ? 0 : 262000,
                                      0x1000U + width * 8 + batch);
    failures += run_pair_case(3, 3, 0, 0x1001U, true);
    failures += run_pair_case(16, 8, 262000, 0x1002U, true);
    // The Qwen4-35B DFlash2 drafter's 16 query / 2 KV heads: its block widths and batches, a
    // partially filled key CTA (two live warps of eight), and both graph modes.
    for (int width = 2; width <= 16; ++width)
        for (const int batch : {1, 2, 3, 8})
            failures += run_pair_case(width, batch, width == 2 && batch == 1 ? 0 : 262000,
                                      0x1100U + width * 8 + batch, false, 16, 2);
    failures += run_pair_case(3, 3, 0, 0x1101U, true, 16, 2);
    failures += run_pair_case(16, 8, 262000, 0x1102U, true, 16, 2);
    failures += expect_pair_refused(16, 8);
    failures += expect_pair_refused(32, 2);
    failures += expect_pair_refused(24, 4);
    for (int h : {2, 4, 6, 8, 12, 16, 24, 32})
        for (int axes : {1, 3}) {
            failures += run_mtp_plane_case(h, 1, axes);
            failures += run_mtp_plane_case(h, 37, axes);
        }
    for (int h : {2, 4})
        for (int axes : {1, 3}) {
            failures += run_mtp_kv_case(h, 17, axes);
            failures += run_mtp_kv_case(h, 256, axes);
        }
    failures += run_single_case(1, 0, 0x2001U, true);
    failures += run_single_case(2048, 260000, 0x2002U, true);
    failures += run_single_case(1, 0, 0x2001U);
    failures += run_single_case(8, 131'069, 0x2002U);
    failures += run_single_case(64, 262'080, 0x2003U);
    failures += run_single_case(1024, 130'048, 0x2004U);
    failures += run_single_case(2048, 260'032, 0x2005U);

    // Text profile: both registered head geometries, widths from one token to a prefill chunk,
    // and both graph modes.
    for (const int tokens : {1, 2, 3, 4, 7, 8, 16, 17, 64, 128, 129, 1024, 4096}) {
        failures += run_text_case(16, 2, tokens, tokens == 1 ? 0 : 131'072, 0x3000U + tokens);
        failures += run_text_case(24, 4, tokens, tokens == 1 ? 0 : 262'000, 0x4000U + tokens);
    }
    // The other instantiated geometries (Qwen3.5 0.8B/2B, 4B/9B, 122B/397B).
    for (const auto& [q, k] : {std::pair{8, 2}, std::pair{16, 4}, std::pair{32, 2}}) {
        for (const int tokens : {1, 4, 17, 256}) {
            failures += run_text_case(q, k, tokens, tokens == 1 ? 0 : 131'072,
                                      0x3200U + 64U * static_cast<unsigned>(q + k) + tokens);
        }
    }
    failures += run_text_case(16, 2, 4, 0, 0x3101U, true);
    failures += run_text_case(24, 4, 16, 262'000, 0x4101U, true);
    // Past the widths the FP64 oracle can afford, and past any ceiling of our own: a prefill
    // chunk is only required to be a positive multiple of 128.
    failures += run_text_wide_case(16, 2, 8320, 0x5001U);
    failures += run_text_wide_case(24, 4, 16384, 0x5002U);

    if (failures != 0) {
        std::cerr << "rmsnorm_rope failures=" << failures << '\n';
        return 1;
    }
    std::cout << "rmsnorm_rope: PASS\n";
    return 0;
}
