#pragma once

#include "ninferno/ops/linear.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace ninferno::test::linear {

enum class ActivationCompute : std::uint8_t {
    A16,
    A8,
    A4,
};

enum class CallForm : std::uint8_t {
    Policy,
    A16Convenience,
};

enum class Comparison : std::uint8_t {
    Full,
    Sampled,
};

struct Invocation {
    std::int32_t t;
    CallForm call_form       = CallForm::Policy;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    bool graph_replay        = false;
};

struct ShapeCase {
    std::int32_t n;
    std::int32_t k;
    std::uint32_t seed;
    Comparison comparison;
    bool verify_input_preservation;
    std::span<const Invocation> invocations;
};

using WeightGenerator = quantized_weight::PackedWeight (*)(std::int32_t, std::int32_t,
                                                           std::uint32_t);

quantized_weight::PackedWeight make_q4_g64_fp16_weight(std::int32_t n, std::int32_t k,
                                                       std::uint32_t seed);
quantized_weight::PackedWeight make_q5_g64_fp16_weight(std::int32_t n, std::int32_t k,
                                                       std::uint32_t seed);
quantized_weight::PackedWeight make_q6_g64_fp16_weight(std::int32_t n, std::int32_t k,
                                                       std::uint32_t seed);
quantized_weight::PackedWeight make_q8_g32_fp16_weight(std::int32_t n, std::int32_t k,
                                                       std::uint32_t seed);
quantized_weight::PackedWeight make_nvfp4_weight(std::int32_t n, std::int32_t k,
                                                 std::uint32_t seed);
quantized_weight::PackedWeight make_fp8_weight(std::int32_t n, std::int32_t k, std::uint32_t seed);
// Its multipliers are FP32 words no BF16 word holds.
quantized_weight::PackedWeight make_fp8_f32_weight(std::int32_t n, std::int32_t k,
                                                   std::uint32_t seed);

// Whether this build runs the weights `generator` makes: every format does, through the generic
// path where no native kernel is built.
inline bool generator_runs(WeightGenerator, std::string_view) { return true; }

// As above, under `policy`: AllowA8 over FP8 weights is the E4M3 mma.sync route (sm_89 or later).
// Without it the call takes the A16 route, which a check of the A8 route does not describe.
inline bool generator_runs(WeightGenerator generator, ops::LinearPolicy policy,
                           std::string_view label) {
    if (!generator_runs(generator, label)) { return false; }
    const bool fp8 = generator == make_fp8_weight || generator == make_fp8_f32_weight;
    if (!fp8 || policy != ops::LinearPolicy::AllowA8 ||
        fp8_mma_available()) {
        return true;
    }
    std::cout << "SKIP " << label << ": FP8 A8 needs the E4M3 mma.sync of sm_89 or later\n";
    return false;
}

// body(begin, end) over the parts of [0, count), on as many threads as `work` (multiply-adds, or
// what takes as long) is worth.
void in_parallel(std::int32_t count, std::int64_t work,
                 const std::function<void(std::int32_t, std::int32_t)>& body);

// quantized_weight::materialize_rows_fp32 on every core.
std::vector<float> decoded_rows(const quantized_weight::PackedWeight& weight,
                                std::span<const std::int32_t> rows);

void cpu_linear_gemm_fp64(const float* weight, const float* activation, double* output,
                          std::int32_t n, std::int32_t k, std::int32_t t);

bool cuda_available();

int run_shape(std::string_view label, ActivationCompute activation_compute,
              WeightGenerator generator, const ShapeCase& shape);

// A declared token interval must reserve enough space for every public point it contains.
int verify_workspace_envelopes(QType qtype, std::int32_t n, std::int32_t k);

// The criterion of outputs compared with the sums of the activation itself, by activation-compute
// path, for tests that build their own cases (control arms, isolated K segments). run_shape judges
// by it, but an FP4 call: that one meets A16's against the sums of what its quantizer makes of the
// activation (nvfp4_a4_activation), whose rounding is not the kernel's.
ReductionCriterion linear_criterion(ActivationCompute activation_compute);

// The W4A8 route's activation quantization (generic_w4a8.cu), in the same FP32 operations: per
// token and 32 values, s = amax/127 and q = rint(x * (127/amax)) clamped to [-127, 127]; x_q = q*s.
// The I8 route's (generic_i8.cu) is the same per 64 values. The ring's (`fused`) rounds the exact
// product once, to the nearest integer (generic_ring_quantize.cuh code_bits), not the FP32 product:
// of these activations, multiples of one power of two a superblock, one code in 300 differs.
void quantize_a8(std::vector<float>& x, std::int32_t k, int group = 32, bool fused = false);

// The activation run_shape feeds a path: token-major BF16 bits, T rows of K values. The tokens'
// largest values lie up to twelve binades apart, those of a token's superblocks (256 values) up to
// three (A4: four and two).
std::vector<std::uint16_t> make_linear_activation(std::int32_t k, std::int32_t t,
                                                  std::uint32_t seed,
                                                  ActivationCompute activation_compute);

// The power of two token `token` of that activation is times: what an epilogue adds to its outputs
// has to be of their size to show.
float linear_token_scale(std::int32_t token, std::uint32_t seed, ActivationCompute compute);

// The root mean square of each token's K values (1 for a token of zeros). Outputs divided by it, or
// by its square where they are a product of two projections, count alike in a criterion over all of
// them, a small token's as a large one's.
std::vector<double> token_sizes(std::span<const float> activation, std::int32_t k);
void divide_by_token(std::span<double> outputs, std::span<const double> sizes,
                     bool product = false);

} // namespace ninferno::test::linear
