// segmented_swiglu (ninferno/ops/segmented_projection.h): the SwiGLU / GeGLU of a gate and an up
// weight stored apart (a GGUF layer's ffn_gate and ffn_up, often of two formats). At decode and
// verify widths where a call of either half alone runs on ggml's vector kernel, x is quantized once
// and the activation is the up product's epilogue (generic::ggml_vec_gated_pair: one gated launch
// for a pair of one format, the gate's FP32 plane and a GateProduct epilogue for two), and on its
// matrix kernel likewise (ggml_mmq_gated_pair); elsewhere the projection and a separate activation
// kernel. Every pair below, of one format and of two, against the FP64 oracle of the unquantized x
// under the A8 allowance; and, wherever the vector pair runs at two widths, each token's bytes
// equal at both (the vector kernel sums a token alone).
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/segmented_projection.h"

#include "core/arena.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "ops/route_pins.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
using namespace ninferno::test::linear;

namespace {

namespace generic = ops::detail::generic;

struct Pair {
    QType gate;
    QType up;
};

const char* name(QType q) {
    switch (q) {
    case QType::GGML_Q2_K:
        return "q2_k";
    case QType::GGML_Q4_K:
        return "q4_k";
    case QType::GGML_Q5_K:
        return "q5_k";
    case QType::GGML_Q6_K:
        return "q6_k";
    case QType::GGML_IQ4_XS:
        return "iq4_xs";
    case QType::GGML_IQ3_XXS:
        return "iq3_xxs";
    case QType::GGML_IQ3_S:
        return "iq3_s";
    case QType::GGML_Q3_K:
        return "q3_k";
    case QType::GGML_IQ2_XXS:
        return "iq2_xxs";
    case QType::GGML_IQ2_XS:
        return "iq2_xs";
    case QType::GGML_IQ2_S:
        return "iq2_s";
    case QType::GGML_IQ1_S:
        return "iq1_s";
    case QType::GGML_IQ1_M:
        return "iq1_m";
    case QType::GGML_Q4_0:
        return "q4_0";
    case QType::GGML_Q4_1:
        return "q4_1";
    case QType::GGML_Q5_0:
        return "q5_0";
    case QType::GGML_Q5_1:
        return "q5_1";
    case QType::GGML_IQ4_NL:
        return "iq4_nl";
    default:
        return "?";
    }
}

// The kernel family of every call of 1 to 16 tokens (--decode-route), for a scope.
struct Pins {
    explicit Pins(DecodeRoute decode) { ops::set_route_pins({.decode = decode}); }

    ~Pins() { ops::set_route_pins({}); }

    Pins(const Pins&)            = delete;
    Pins& operator=(const Pins&) = delete;
};

struct Result {
    int failures = 0;
    bool reads   = false; // the pair's kernel has both formats, at this K
    bool paired  = false;
    std::vector<std::uint16_t> bits; // [rows, T]
};

Result check(const Pair& p, std::int32_t rows, std::int32_t k, std::int32_t t, bool gelu,
             std::uint32_t seed) {
    const auto policy       = ops::LinearPolicy::AllowA8;
    const std::string label = std::string(name(p.gate)) + "/" + name(p.up) +
                              (gelu ? " geglu" : " swiglu") + " [" + std::to_string(rows) + "," +
                              std::to_string(k) + "] T=" + std::to_string(t);
    Result r;
    const auto gate_host = quantized_weight::make_patterned_weight(p.gate, rows, k, seed);
    const auto up_host   = quantized_weight::make_patterned_weight(p.up, rows, k, seed + 1U);
    DeviceBuffer gate_payload(gate_host.payload.size()), up_payload(up_host.payload.size());
    gate_payload.copy_from_host(gate_host.payload.data(), gate_payload.bytes);
    up_payload.copy_from_host(up_host.payload.data(), up_payload.bytes);
    const Weight gate = gate_host.device_weight(gate_payload.p);
    const Weight up   = up_host.device_weight(up_payload.p);

    const auto activation = make_linear_activation(k, t, seed + 7U, ActivationCompute::A8);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    const Tensor tx(x.p, DType::BF16, {k, t});
    DeviceBuffer out(static_cast<std::size_t>(rows) * t * 2);
    cuda_check(cudaMemset(out.p, 0xff, out.bytes), "poison");
    Tensor tout(out.p, DType::BF16, {rows, t});

    ops::SegmentedProjectionWeights weights;
    weights.slices.push_back({gate, 0, rows, policy});
    weights.slices.push_back({up, 0, rows, policy});
    DeviceArena workspace(ops::segmented_swiglu_workspace_capacity_bytes(weights, t, t));
    // One launch does both halves' work: of ggml's vector kernel to its widest call, of its matrix
    // kernel past it.
    const auto kernel =
        t <= generic::kGgmlVecMaxTokens ? generic::Family::GgmlVec : generic::Family::GgmlMmq;
    const auto alone = [&](const Weight& w) {
        const generic::Problem half{w.qtype, policy, rows, k, generic::Epilogue::Store};
        const generic::CallLayout call{.ldx    = k,
                                       .tokens = t,
                                       .rows   = rows,
                                       .workspace_free =
                                           generic::workspace_capacity_bytes(half, &w, t, t)};
        return generic::launch_answer(half, w, ops::prefill_routes_active(), call).executed.family;
    };
    r.reads = generic::route_admits({kernel, 0}, gate, policy) &&
              generic::route_admits({kernel, 0}, up, policy);
    r.paired = generic::gated_pair_launches(kernel, {&gate, policy, 0}, {&up, policy, 0},
                                            ops::prefill_routes_active(),
                                            {.ldx = k, .tokens = t, .rows = rows})
                   .has_value();
    if (kernel == generic::Family::GgmlVec &&
        (generic::ggml_vec_takes_tuned(tx, gate, policy, 0, rows, workspace.capacity(), nullptr) !=
             (alone(gate) == kernel) ||
         generic::ggml_vec_takes_tuned(tx, gate, policy, 0, rows, 0, nullptr))) {
        std::cerr << label << ": the shared activation is not the vector kernel's calls'\n";
        ++r.failures;
    }
    if (ops::segmented_swiglu_pair(tx, weights, gelu, tout, workspace, nullptr) != r.paired) {
        std::cerr << label << ": the pair did not go the way decided for it\n";
        ++r.failures;
    }
    cuda_check(cudaMemset(out.p, 0xff, out.bytes), "poison");
    ops::segmented_swiglu(tx, weights, gelu, tout, workspace, nullptr);
    cuda_check(cudaDeviceSynchronize(), "run");
    r.bits = from_device<std::uint16_t>(out, static_cast<std::size_t>(rows) * t);

    std::vector<std::int32_t> all(static_cast<std::size_t>(rows));
    std::iota(all.begin(), all.end(), 0);
    const auto wg = decoded_rows(gate_host, all);
    const auto wu = decoded_rows(up_host, all);
    std::vector<float> xa(activation.size());
    for (std::size_t i = 0; i < activation.size(); ++i) xa[i] = bf16_to_f32(activation[i]);
    std::vector<double> g(static_cast<std::size_t>(rows) * t), u(g.size());
    cpu_linear_gemm_fp64(wg.data(), xa.data(), g.data(), rows, k, t);
    cpu_linear_gemm_fp64(wu.data(), xa.data(), u.data(), rows, k, t);
    std::vector<double> got(g.size()), ref(g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        const double v = g[i];
        const double a =
            gelu ? 0.5 * v * (1.0 + std::tanh(0.79788456080286535588 * (v + 0.044715 * v * v * v)))
                 : v / (1.0 + std::exp(-v));
        ref[i] = a * u[i];
        if (r.bits[i] == 0xffffU) {
            std::cerr << label << ": output retains poison\n";
            ++r.failures;
            return r;
        }
        got[i] = bf16_to_f32(r.bits[i]);
    }
    // Each token in units of its activation (token_sizes), the outputs being products of two.
    const auto sizes = token_sizes(xa, k);
    divide_by_token(got, sizes, true);
    divide_by_token(ref, sizes, true);
    r.failures += verify_reduction(label + (r.paired ? " pair" : " separate"), got, ref,
                                   linear_criterion(ActivationCompute::A8));
    return r;
}

} // namespace

int main() {
    if (!cuda_available()) {
        std::cout << "SKIP segmented swiglu: no CUDA device\n";
        return 77;
    }
    const std::vector<Pair> pairs = {
        {QType::GGML_Q2_K, QType::GGML_Q2_K},     {QType::GGML_Q4_K, QType::GGML_Q4_K},
        {QType::GGML_Q5_K, QType::GGML_Q5_K},     {QType::GGML_Q6_K, QType::GGML_Q6_K},
        {QType::GGML_IQ4_XS, QType::GGML_IQ4_XS}, {QType::GGML_IQ3_XXS, QType::GGML_IQ3_XXS},
        {QType::GGML_IQ3_S, QType::GGML_IQ3_S},   {QType::GGML_IQ3_XXS, QType::GGML_IQ3_S},
        {QType::GGML_IQ3_S, QType::GGML_IQ4_XS},  {QType::GGML_IQ4_XS, QType::GGML_IQ3_XXS},
        {QType::GGML_Q4_K, QType::GGML_Q6_K},     {QType::GGML_Q6_K, QType::GGML_Q4_K},
        {QType::GGML_Q2_K, QType::GGML_IQ3_XXS},  {QType::GGML_IQ4_XS, QType::GGML_Q5_K},
        {QType::GGML_Q3_K, QType::GGML_Q3_K},     {QType::GGML_IQ2_XXS, QType::GGML_IQ2_XXS},
        {QType::GGML_IQ2_XS, QType::GGML_IQ2_XS}, {QType::GGML_IQ2_S, QType::GGML_IQ2_S},
        {QType::GGML_IQ1_S, QType::GGML_IQ1_S},   {QType::GGML_IQ2_XXS, QType::GGML_IQ2_S},
        {QType::GGML_IQ1_S, QType::GGML_Q3_K},    {QType::GGML_Q3_K, QType::GGML_IQ4_XS},
        {QType::GGML_IQ1_M, QType::GGML_IQ1_M},   {QType::GGML_IQ1_M, QType::GGML_IQ2_XXS},
        {QType::GGML_Q4_0, QType::GGML_Q4_0},     {QType::GGML_Q4_1, QType::GGML_Q4_1},
        {QType::GGML_Q5_0, QType::GGML_Q5_0},     {QType::GGML_Q5_1, QType::GGML_Q5_1},
        {QType::GGML_IQ4_NL, QType::GGML_IQ4_NL}, {QType::GGML_Q4_0, QType::GGML_Q5_1},
        {QType::GGML_IQ4_NL, QType::GGML_Q4_K},   {QType::GGML_Q5_0, QType::GGML_IQ4_XS},
    };
    int failures = 0, paired = 0, invariant = 0, matrix_paired = 0;
    // As the engine decides, which may send no call here to either kernel, and pinned to them, so
    // that every board checks their arithmetic.
    for (const bool pinned : {false, true}) {
        const auto run = [&](const Pair& p, std::int32_t rows, std::int32_t k, std::int32_t t,
                             bool gelu, std::uint32_t seed) {
            const bool vector = t <= generic::kGgmlVecMaxTokens;
            const Pins pins(!pinned  ? DecodeRoute::Auto
                            : vector ? DecodeRoute::Vec
                                     : DecodeRoute::Mmq);
            Result r = check(p, rows, k, t, gelu, seed);
            (vector ? paired : matrix_paired) += r.paired ? 1 : 0;
            if (pinned && r.reads && !r.paired &&
                generic::pin_family_on_device(ops::route_pins().decode)) {
                std::cerr << "FAIL " << name(p.gate) << "/" << name(p.up) << " [" << rows << ","
                          << k << "] T=" << t
                          << ": both halves pinned to one kernel, and no pair\n";
                ++r.failures;
            }
            failures += r.failures;
            return r;
        };
        for (const auto& p : pairs) {
            for (const auto& [rows, k] : std::vector<std::pair<std::int32_t, std::int32_t>>{
                     {640, 5120}, {336, 2560}, {200, 1280}, {128, 2880}}) {
                // K 2880 (gpt-oss): whole blocks of the 32-value formats only.
                const auto small = [](QType q) {
                    return q == QType::GGML_Q4_0 || q == QType::GGML_Q4_1 ||
                           q == QType::GGML_Q5_0 || q == QType::GGML_Q5_1 ||
                           q == QType::GGML_IQ4_NL;
                };
                if (k % 256 != 0 && !(small(p.gate) && small(p.up))) continue;
                for (const bool gelu : {false, true}) {
                    if (gelu && p.gate != p.up && p.gate != QType::GGML_IQ3_XXS) continue;
                    const std::uint32_t seed = 101U + static_cast<std::uint32_t>(k);
                    const Result wide        = run(p, rows, k, 8, gelu, seed);
                    // The matrix kernel's band (whole 128-row tiles), against the FP64 reference
                    // only.
                    for (const std::int32_t t : {9, 12, 16}) {
                        if (rows % 128 == 0) run(p, rows, k, t, gelu, seed);
                    }
                    // A prefill of two of the matrix kernel's slices (one shape: the FP64
                    // reference grows with T).
                    if (!pinned && rows == 640 && k == 5120) {
                        failures += check(p, 256, 1024, 520, gelu, seed).failures;
                    }
                    for (const std::int32_t t : {1, 2, 3, 4, 5, 6, 7}) {
                        const Result narrow = run(p, rows, k, t, gelu, seed);
                        if (!(narrow.paired && wide.paired)) continue;
                        // The activation of token j is the same at both widths (seeded by column).
                        const auto a8 =
                            make_linear_activation(k, 8, seed + 7U, ActivationCompute::A8);
                        const auto at =
                            make_linear_activation(k, t, seed + 7U, ActivationCompute::A8);
                        if (!std::equal(at.begin(), at.end(), a8.begin())) continue;
                        ++invariant;
                        if (std::memcmp(narrow.bits.data(), wide.bits.data(),
                                        narrow.bits.size() * 2) != 0) {
                            std::cerr << "FAIL " << name(p.gate) << "/" << name(p.up) << " ["
                                      << rows << "," << k << "]: T=" << t
                                      << " tokens differ from the same tokens at T=8\n";
                            ++failures;
                        }
                    }
                }
            }
        }
    }
    std::cout << "segmented swiglu: " << paired << " paired calls, " << matrix_paired
              << " matrix-kernel pairs, " << invariant << " width comparisons\n";
    if (failures != 0) {
        std::cerr << "segmented swiglu: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "segmented swiglu: all cases passed\n";
    return 0;
}
