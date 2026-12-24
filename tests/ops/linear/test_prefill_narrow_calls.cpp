// A prefill's narrow call (ninferno/ops/prefill_routes.h, prefill_route_tokens): what is left of a
// prompt for its last call can be 1 to 16 tokens, and each of them gets the bytes the wide call
// would have given it that held it too. Every format under every activation policy it has, stored,
// added and gated, on a shape of the generic path with tiles for a part of the board and on one
// with more than it holds at once.
//
// Two kernels cut K by the call (route_is_token_invariant):
//   - ggml's matrix kernel by the tiles of the piece it runs. They are wider than a narrow call, so
//     a token has one set of bytes in every piece up to 48 tokens, the narrowest tile a format has
//     at that width.
//   - The ring tile, which takes the calls one pass of it holds, by its columns, eight at least: a
//     token has the bytes of a call that fills them.
#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "core/format_facts.h"
#include "core/weight.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_add.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring_shape.h"
#include "ops/generic/route_table.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
using namespace ninferno::test::linear;
namespace generic = ninferno::ops::detail::generic;

enum class Op : std::uint8_t { Store, Add, SwiGlu, GeGlu };

constexpr const char* kOpNames[] = {"store", "add", "swiglu", "geglu"};

constexpr QType kFormats[] = {QType::BF16,
                              QType::Q4_G64_FP16,
                              QType::Q5_G64_FP16,
                              QType::Q6_G64_FP16,
                              QType::Q8_G32_FP16,
                              QType::Q3_G128_FP16,
                              QType::Q3_G64_FP16,
                              QType::NVFP4,
                              QType::FP8_E4M3FN_ROW_BF16,
                              QType::FP8_E4M3FN_ROW_F32,
                              QType::FP8_E4M3FN_B128_F32,
                              QType::MXFP4,
                              QType::U4_G128_ZP_FP16,
                              QType::U4_G32_ZP_FP16,
                              QType::U4_G64_ZP_FP16,
                              QType::GGML_Q4_K,
                              QType::GGML_Q5_K,
                              QType::GGML_Q6_K,
                              QType::GGML_Q3_K,
                              QType::GGML_Q2_K,
                              QType::GGML_IQ4_XS,
                              QType::GGML_IQ3_XXS,
                              QType::GGML_IQ3_S,
                              QType::GGML_Q4_0,
                              QType::GGML_Q4_1,
                              QType::GGML_Q5_0,
                              QType::GGML_Q5_1,
                              QType::GGML_IQ4_NL,
                              QType::GGML_IQ2_XXS,
                              QType::GGML_IQ2_XS,
                              QType::GGML_IQ2_S,
                              QType::GGML_IQ1_S,
                              QType::GGML_IQ1_M,
                              QType::GGML_TQ1_0,
                              QType::GGML_TQ2_0,
                              QType::GGML_Q1_0,
                              QType::GGML_Q2_0};

struct Shape {
    std::int32_t rows, k;
};

constexpr Shape kShapes[] = {{1280, 2304}, {4096, 3840}, {15360, 3840}};

quantized_weight::PackedWeight packed_weight(QType qtype, std::int32_t n, std::int32_t k) {
    constexpr std::uint32_t kSeed = 7;
    switch (qtype) {
    case QType::Q4_G64_FP16:
        return make_q4_g64_fp16_weight(n, k, kSeed);
    case QType::Q5_G64_FP16:
        return make_q5_g64_fp16_weight(n, k, kSeed);
    case QType::Q6_G64_FP16:
        return make_q6_g64_fp16_weight(n, k, kSeed);
    case QType::Q8_G32_FP16:
        return make_q8_g32_fp16_weight(n, k, kSeed);
    case QType::NVFP4:
        return make_nvfp4_weight(n, k, kSeed);
    case QType::FP8_E4M3FN_ROW_BF16:
        return make_fp8_weight(n, k, kSeed);
    default:
        return quantized_weight::make_patterned_weight(qtype, n, k, kSeed);
    }
}

struct DeviceWeight {
    DeviceBuffer payload;
    Weight weight;
};

DeviceWeight weight_of(QType qtype, std::int32_t n, std::int32_t k) {
    const auto placed = [](const auto& host, const auto& bytes) {
        DeviceBuffer payload(bytes.size() * sizeof(bytes[0]));
        payload.copy_from_host(bytes.data(), payload.bytes);
        const Weight weight = host.device_weight(payload.p);
        return DeviceWeight{std::move(payload), weight};
    };
    if (qtype == QType::BF16) {
        const auto host = direct_bf16_weight::make_patterned(n, k, 7);
        return placed(host, host.bits);
    }
    const auto host = packed_weight(qtype, n, k);
    return placed(host, host.payload);
}

// Normal values over thirteen octaves: their partial sums round in FP32, so another order of the
// additions shows.
std::vector<std::uint16_t> activation(std::int32_t rows, std::int32_t tokens, std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<int> octave(-6, 6);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(rows) * tokens);
    for (auto& v : out) v = f32_to_bf16(std::ldexp(normal(generator), octave(generator)));
    return out;
}

struct Case {
    Op op;
    const Weight& weight;
    ops::LinearPolicy policy;

    [[nodiscard]] bool gated() const { return op == Op::SwiGlu || op == Op::GeGlu; }

    [[nodiscard]] std::int32_t rows() const { return gated() ? weight.n / 2 : weight.n; }

    [[nodiscard]] generic::Problem problem() const {
        return {weight.qtype, policy, rows(), weight.k,
                gated()         ? generic::Epilogue::SwiGlu
                : op == Op::Add ? generic::Epilogue::AddResidual
                                : generic::Epilogue::Store};
    }

    [[nodiscard]] std::size_t workspace_bytes(std::int32_t tokens) const {
        switch (op) {
        case Op::Store:
            return ops::linear_workspace_capacity_bytes(weight.qtype, weight.n, weight.k, policy,
                                                        tokens, tokens);
        case Op::Add:
            return ops::linear_add_workspace_capacity_bytes(weight.qtype, weight.n, weight.k,
                                                            policy, tokens, tokens);
        case Op::SwiGlu:
            return ops::linear_swiglu_workspace_capacity_bytes(weight.qtype, weight.n, weight.k,
                                                               policy, tokens, tokens);
        case Op::GeGlu:
            return ops::linear_geglu_workspace_capacity_bytes(weight.qtype, weight.n, weight.k,
                                                              policy, tokens, tokens);
        }
        throw std::logic_error("op");
    }

    // The columns [offset, offset + tokens) of `x` as a call of their own, in the workspace the op
    // asks for a call of that width.
    [[nodiscard]] std::vector<std::uint16_t> run(const DeviceBuffer& x,
                                                 const std::vector<std::uint16_t>& residual,
                                                 std::int32_t offset, std::int32_t tokens) const {
        const std::size_t values = static_cast<std::size_t>(rows()) * tokens;
        DeviceBuffer out(values * 2);
        out.copy_from_host(residual.data() + static_cast<std::size_t>(offset) * rows(), out.bytes);
        Tensor tx(static_cast<std::uint16_t*>(x.p) + static_cast<std::size_t>(offset) * weight.k,
                  DType::BF16, {weight.k, tokens});
        Tensor tout(out.p, DType::BF16, {rows(), tokens});
        DeviceArena workspace(std::max<std::size_t>(workspace_bytes(tokens), 256));
        switch (op) {
        case Op::Store:
            ops::linear(tx, weight, tout, policy, workspace, nullptr);
            break;
        case Op::Add:
            ops::linear_add(tx, weight, tout, policy, workspace, nullptr);
            break;
        case Op::SwiGlu:
            ops::linear_swiglu(tx, weight, tout, policy, workspace, nullptr);
            break;
        case Op::GeGlu:
            ops::linear_geglu(tx, weight, tout, policy, workspace, nullptr);
            break;
        }
        cuda_check(cudaDeviceSynchronize(), "run");
        std::vector<std::uint16_t> host(values);
        cuda_check(cudaMemcpy(host.data(), out.p, out.bytes, cudaMemcpyDeviceToHost), "download");
        return host;
    }
};

int check(const Case& c, const std::string& format, const char* policy) {
    const std::string label = format + ' ' + policy + ' ' + kOpNames[static_cast<int>(c.op)] +
                              " [" + std::to_string(c.weight.n) + ',' + std::to_string(c.weight.k) +
                              ']';
    const auto route_at = [&](std::int32_t tokens) {
        return generic::select_route(c.problem(), c.weight, tokens, true);
    };
    const generic::Route band = route_at(17);
    const bool ring           = band.family == generic::Family::RingMma;
    const std::int32_t wide   = ring || band.family == generic::Family::GgmlMmq ? 48 : 300;
    const auto x_host         = activation(c.weight.k, wide, 11);
    const auto residual       = activation(c.rows(), wide, 13);
    DeviceBuffer x(x_host.size() * 2);
    x.copy_from_host(x_host.data(), x.bytes);
    const std::uint64_t demotions = generic::route_demotion_count();
    int failures                  = 0;
    const auto row                = static_cast<std::size_t>(c.rows());
    // The tokens of `x` by calls of one width.
    std::map<std::int32_t, std::vector<std::uint16_t>> references;
    const auto reference_of = [&](std::int32_t width) -> const std::vector<std::uint16_t>& {
        std::vector<std::uint16_t>& all = references[width];
        for (std::int32_t at = 0; all.size() < row * wide; at += width) {
            const auto part = c.run(x, residual, at, width);
            all.insert(all.end(), part.begin(), part.end());
        }
        return all;
    };
    const auto compare = [&](std::int32_t offset, std::int32_t tokens) {
        const auto got           = c.run(x, residual, offset, tokens);
        const generic::Route own = route_at(tokens);
        const std::int32_t width = ring ? generic::ring_columns(own.schedule, tokens) : wide;
        const auto& reference    = reference_of(width);
        for (std::int32_t t = 0; t < tokens; ++t) {
            if (std::memcmp(got.data() + t * row, reference.data() + (offset + t) * row, row * 2) ==
                0)
                continue;
            std::cerr << "DIFFERS " << label << ": " << tokens << " tokens at " << offset
                      << ", token " << t << " (" << generic::route_name(own) << " against "
                      << generic::route_name(route_at(width)) << " at " << width << ")\n";
            ++failures;
            return;
        }
    };
    for (std::int32_t tokens = 1; tokens <= 17; ++tokens) compare(0, tokens);
    compare(1, 1);
    compare(5, 3);
    compare(16, 16);
    compare(31, 7);
    compare(wide - 1, 1);
    if (generic::route_demotion_count() != demotions) {
        std::cerr << label << ": a call did not get the workspace of its route\n";
        ++failures;
    }
    if (failures == 0) {
        std::cout << label << ": 1 to 17 tokens as in "
                  << (ring ? "a whole tile" : std::to_string(wide)) << " ("
                  << generic::route_name(band) << ")\n";
    }
    return failures;
}

} // namespace

int main() {
    if (!cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const ops::ScopedPrefillRoutes prefill;
    int failures = 0, cases = 0;
    for (const QType qtype : kFormats) {
        for (const Shape shape : kShapes) {
            const DeviceWeight stored = weight_of(qtype, shape.rows, shape.k);
            const Weight& weight      = stored.weight;
            if (!generic::supports(weight)) continue;
            const std::string format = generic::format_label(qtype);
            for (const auto& [policy, name] : {std::pair{ops::LinearPolicy::A16Only, "a16"},
                                               std::pair{ops::LinearPolicy::AllowA8, "a8"},
                                               std::pair{ops::LinearPolicy::AllowA4, "a4"}}) {
                if (policy == ops::LinearPolicy::AllowA4 && qtype != QType::NVFP4) continue;
                for (const Op op : {Op::Store, Op::Add, Op::SwiGlu, Op::GeGlu}) {
                    const Case c{op, weight, policy};
                    try {
                        failures += check(c, format, name);
                    } catch (const std::exception& error) {
                        std::cerr << format << ' ' << name << ' ' << kOpNames[static_cast<int>(op)]
                                  << " [" << shape.rows << ',' << shape.k << "]: " << error.what()
                                  << '\n';
                        ++failures;
                    }
                    ++cases;
                }
            }
        }
    }
    std::cout << (failures == 0 ? "OK: " : "FAIL: ") << cases << " cases, " << failures
              << " failures\n";
    return failures == 0 ? 0 : 1;
}
