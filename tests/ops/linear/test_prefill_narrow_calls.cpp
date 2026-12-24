// A prefill's narrow call (ninferno/ops/prefill_routes.h, prefill_route_tokens): what is left of a
// prompt for its last call can be 1 to 16 tokens, and each of them gets the bytes the wide call
// would have given it that held it too. Every format under every activation policy it has, stored,
// added and gated, on a shape of the generic path with tiles for a part of the board and on one
// with more than it holds at once.
//
<<<<<<< HEAD
// Two kernels cut K by the call (route_is_token_invariant):
//   - ggml's matrix kernel by the tiles of the piece it runs. They are wider than a narrow call, so
//     a token has one set of bytes in every piece up to 48 tokens, the narrowest tile a format has
//     at that width.
//   - The ring tile, which takes the calls one pass of it holds, by its columns, eight at least: a
//     token has the bytes of a call that fills them.
=======
// ggml's matrix kernel is the exception: it splits K by the tiles of the piece it runs
// (route_is_token_invariant). A narrow call is a tile the board may fill with more columns, and its
// tokens have the bytes of the call that fills it.
>>>>>>> fable/join
//
// Then the shapes with kernels of their own, the fused input projections among them: their plans
// choose the arithmetic by prefill_route_tokens and must size their workspace by the same width.
// Every call here runs in what the query gives a call of its width alone. Some of their 16-bit
// kernels choose the split of K by the call's width: there the test is that the call runs.
#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/weight.h"
#include "ninferno/ops/attn_input_proj.h"
#include "ninferno/ops/gdn_input_proj.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_add.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/direct_bf16_weight.h"
#include "ops/generic/generic_gemm.h"
<<<<<<< HEAD
#include "ops/generic/generic_ring_shape.h"
=======
#include "ops/generic/generic_select_internal.h"
>>>>>>> fable/join
#include "ops/generic/route_table.h"
#include "ops/linear/fp8/fp8_policy.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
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

using Outputs = std::vector<std::vector<std::uint16_t>>;

// The columns the activations here hold, and those of a wide call.
constexpr std::int32_t kWide = 300;

// One layer. `run` makes a call of its own of the columns [offset, offset + tokens), in the
// workspace the op asks for a call of that width.
struct Layer {
    std::string label;
    std::vector<std::int32_t> outputs; // the rows of each
    std::function<Outputs(std::int32_t offset, std::int32_t tokens)> run;
    // The tokens of a call whose bytes a token of a call of `tokens` has.
    std::function<std::int32_t(std::int32_t tokens)> reference;
    // False where the layer's kernels split K by the call's width: its calls must run, no more.
    bool same_bytes = true;
};

// A whole column tile of ggml's matrix kernel; of the other routes any call.
std::int32_t reference_tokens(const generic::Problem& problem, const Weight& weight,
                              std::int32_t tokens) {
    const generic::Route route = generic::select_route(problem, weight, tokens, true);
    if (route.family != generic::Family::GgmlMmq) return kWide;
    return generic::mmq_column_width(device_class(), problem, tokens);
}

<<<<<<< HEAD
int check(const Case& c, const std::string& format, const char* policy, bool same_bytes = true) {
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
        const auto got = c.run(x, residual, offset, tokens);
        if (!same_bytes) return;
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
=======
int check(const Layer& layer) {
    int failures = 0;
    std::map<std::pair<std::int32_t, std::int32_t>, Outputs> whole; // by the first token and width
    const std::uint64_t demotions = generic::route_demotion_count();
    const auto compare            = [&](std::int32_t offset, std::int32_t tokens) {
        const Outputs got = layer.run(offset, tokens);
        if (!layer.same_bytes) return;
        const std::int32_t width = layer.reference(tokens);
        const std::int32_t begin = std::max(0, offset + tokens - width);
        Outputs& want            = whole[{begin, width}];
        if (want.empty()) want = layer.run(begin, width);
        for (std::size_t i = 0; i < got.size(); ++i) {
            const auto shift = static_cast<std::ptrdiff_t>(offset - begin) * layer.outputs[i];
            if (std::equal(got[i].begin(), got[i].end(), want[i].begin() + shift)) continue;
            std::cerr << "DIFFERS " << layer.label << ": " << tokens << " tokens at " << offset
                      << " against " << width << " at " << begin << ", output " << i << '\n';
>>>>>>> fable/join
            ++failures;
            return;
        }
    };
    try {
        for (std::int32_t tokens = 1; tokens <= 17; ++tokens) compare(0, tokens);
        compare(1, 1);
        compare(5, 3);
        compare(16, 16);
        compare(31, 7);
        compare(kWide - 1, 1);
    } catch (const std::exception& error) {
        std::cerr << "THROWS " << layer.label << ": " << error.what() << '\n';
        ++failures;
    }
    if (generic::route_demotion_count() != demotions) {
        std::cerr << layer.label << ": a call did not get the workspace of its route\n";
        ++failures;
    }
    if (failures == 0) {
<<<<<<< HEAD
        std::cout << label << (same_bytes ? ": 1 to 17 tokens as in " : ": 1 to 17 tokens beside ")
                  << (ring ? "a whole tile" : std::to_string(wide)) << " ("
                  << generic::route_name(band) << ")\n";
    }
    return failures;
}

// A shape with kernels of its own, in the op that has them.
struct Registered {
    QType qtype;
    Shape shape;
    Op op;
};

constexpr Registered kRegistered[] = {
    {QType::NVFP4, {14336, 5120}, Op::Store},
    {QType::NVFP4, {16384, 5120}, Op::Store},
    {QType::NVFP4, {34816, 5120}, Op::SwiGlu},
    {QType::NVFP4, {5120, 6144}, Op::Add},
    {QType::NVFP4, {5120, 17408}, Op::Add},
    {QType::FP8_E4M3FN_ROW_BF16, {14336, 5120}, Op::Store},
    {QType::FP8_E4M3FN_ROW_BF16, {16384, 5120}, Op::Store},
    {QType::FP8_E4M3FN_ROW_BF16, {34816, 5120}, Op::SwiGlu},
    {QType::FP8_E4M3FN_ROW_BF16, {5120, 6144}, Op::Add},
    {QType::FP8_E4M3FN_ROW_BF16, {5120, 17408}, Op::Add},
    {QType::Q8_G32_FP16, {12288, 2048}, Op::SwiGlu},
    {QType::Q8_G32_FP16, {2048, 4096}, Op::Add},
    {QType::Q8_G32_FP16, {5120, 6144}, Op::Add},
    {QType::Q4_G64_FP16, {34816, 5120}, Op::SwiGlu},
    {QType::Q5_G64_FP16, {5120, 6144}, Op::Add},
    {QType::BF16, {5120, 6144}, Op::Add},
};

constexpr std::int32_t kProjectionTokens = 48;

// The tokens of the call whose bytes a token of a call of `tokens` has: the ring's tile filled, or
// all the columns the test has.
std::int32_t projection_reference(const Weight& weight, ops::LinearPolicy policy,
                                  std::int32_t tokens) {
    const generic::Route route = generic::select_route(
        {weight.qtype, policy, weight.n, weight.k, generic::Epilogue::Store}, weight, tokens, true);
    return route.family == generic::Family::RingMma ? generic::ring_columns(route.schedule, tokens)
                                                    : kProjectionTokens;
}

// A fused input projection: every output of a call, one after another.
struct Projection {
    std::string label;
    std::int32_t hidden;
    std::vector<std::int32_t> outputs; // the rows of each
    std::function<std::int32_t(std::int32_t)> reference; // projection_reference
    std::function<std::size_t(std::int32_t)> workspace_bytes;
    std::function<void(const Tensor&, std::vector<Tensor>&, WorkspaceArena&)> launch;

    // One vector of columns an output.
    [[nodiscard]] std::vector<std::vector<std::uint16_t>>
    run(const DeviceBuffer& x, std::int32_t offset, std::int32_t tokens) const {
        std::vector<DeviceBuffer> stores;
        std::vector<Tensor> tensors;
        for (const std::int32_t rows : outputs) {
            stores.emplace_back(static_cast<std::size_t>(rows) * tokens * 2);
            tensors.emplace_back(stores.back().p, DType::BF16,
                                 std::initializer_list<std::int32_t>{rows, tokens});
        }
        const Tensor tx(static_cast<std::uint16_t*>(x.p) +
                            static_cast<std::size_t>(offset) * hidden,
                        DType::BF16, {hidden, tokens});
        DeviceArena workspace(std::max<std::size_t>(workspace_bytes(tokens), 256));
        launch(tx, tensors, workspace);
        cuda_check(cudaDeviceSynchronize(), "run");
        std::vector<std::vector<std::uint16_t>> host;
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            auto& values = host.emplace_back(static_cast<std::size_t>(outputs[i]) * tokens);
            cuda_check(
                cudaMemcpy(values.data(), stores[i].p, stores[i].bytes, cudaMemcpyDeviceToHost),
                "download");
        }
        return host;
    }
};

int check(const Projection& p, bool same_bytes) {
    const auto x_host = activation(p.hidden, kProjectionTokens, 17);
    DeviceBuffer x(x_host.size() * 2);
    x.copy_from_host(x_host.data(), x.bytes);
    int failures = 0;
    // The columns [begin, begin + width) as one call, by begin and width.
    std::map<std::pair<std::int32_t, std::int32_t>, std::vector<std::vector<std::uint16_t>>> whole;
    const auto compare = [&](std::int32_t offset, std::int32_t tokens) {
        const auto got = p.run(x, offset, tokens);
        if (!same_bytes) return;
        const std::int32_t width = p.reference(tokens);
        const std::int32_t begin = offset / width * width;
        auto& reference          = whole[{begin, width}];
        if (reference.empty()) reference = p.run(x, begin, width);
        for (std::size_t i = 0; i < p.outputs.size(); ++i) {
            const auto row = static_cast<std::ptrdiff_t>(p.outputs[i]);
            if (std::equal(got[i].begin(), got[i].end(),
                           reference[i].begin() + (offset - begin) * row))
                continue;
            std::cerr << "DIFFERS " << p.label << ": " << tokens << " tokens at " << offset
                      << ", output " << i << '\n';
            ++failures;
            return;
        }
    };
    for (const std::int32_t tokens : {1, 2, 4, 7, 12, 16, 17}) compare(0, tokens);
    compare(5, 3);
    compare(33, 7);
    if (failures == 0) {
        std::cout << p.label
                  << (same_bytes ? ": 1 to 17 tokens as in a call of " : ": 1 to 17 tokens beside ")
                  << p.reference(1) << '\n';
=======
        std::cout << layer.label << ": 1 to 17 tokens "
                  << (layer.same_bytes ? "as in " + std::to_string(layer.reference(1)) : "run")
                  << '\n';
>>>>>>> fable/join
    }
    return failures;
}

struct Policy {
    ops::LinearPolicy value;
    const char* name;
};

std::vector<Policy> policies(QType qtype) {
    std::vector<Policy> out{{ops::LinearPolicy::A16Only, "a16"},
                            {ops::LinearPolicy::AllowA8, "a8"}};
    if (qtype == QType::NVFP4) out.push_back({ops::LinearPolicy::AllowA4, "a4"});
    return out;
}

Tensor columns(const DeviceBuffer& data, std::int32_t rows, std::int32_t offset,
               std::int32_t tokens) {
    return {static_cast<std::uint16_t*>(data.p) + static_cast<std::size_t>(offset) * rows,
            DType::BF16,
            {rows, tokens}};
}

// linear, linear_add, linear_swiglu or linear_geglu of one weight.
int check_linear(const Weight& weight, Op op, Policy policy, bool same_bytes = true) {
    const bool gated        = op == Op::SwiGlu || op == Op::GeGlu;
    const std::int32_t rows = gated ? weight.n / 2 : weight.n;
    const generic::Problem problem{weight.qtype, policy.value, rows, weight.k,
                                   gated           ? generic::Epilogue::SwiGlu
                                   : op == Op::Add ? generic::Epilogue::AddResidual
                                                   : generic::Epilogue::Store};
    const DeviceBuffer x = to_device(activation(weight.k, kWide, 11));
    const auto residual  = activation(rows, kWide, 13);
    const auto run       = [&](std::int32_t offset, std::int32_t tokens) -> Outputs {
        const auto first       = residual.begin() + static_cast<std::ptrdiff_t>(offset) * rows;
        const DeviceBuffer out = to_device(
            std::vector<std::uint16_t>(first, first + static_cast<std::ptrdiff_t>(tokens) * rows));
        const Tensor tx  = columns(x, weight.k, offset, tokens);
        Tensor tout      = columns(out, rows, 0, tokens);
        const auto arena = [&](auto&& capacity) {
            return DeviceArena(std::max<std::size_t>(
                capacity(weight.qtype, weight.n, weight.k, policy.value, tokens, tokens), 256));
        };
        switch (op) {
        case Op::Store: {
            DeviceArena ws =
                arena([](auto... a) { return ops::linear_workspace_capacity_bytes(a...); });
            ops::linear(tx, weight, tout, policy.value, ws, nullptr);
            break;
        }
        case Op::Add: {
            DeviceArena ws =
                arena([](auto... a) { return ops::linear_add_workspace_capacity_bytes(a...); });
            ops::linear_add(tx, weight, tout, policy.value, ws, nullptr);
            break;
        }
        case Op::SwiGlu: {
            DeviceArena ws =
                arena([](auto... a) { return ops::linear_swiglu_workspace_capacity_bytes(a...); });
            ops::linear_swiglu(tx, weight, tout, policy.value, ws, nullptr);
            break;
        }
        case Op::GeGlu: {
            DeviceArena ws =
                arena([](auto... a) { return ops::linear_geglu_workspace_capacity_bytes(a...); });
            ops::linear_geglu(tx, weight, tout, policy.value, ws, nullptr);
            break;
        }
        }
        cuda_check(cudaDeviceSynchronize(), "run");
        return {from_device<std::uint16_t>(out, out.bytes / 2)};
    };
    return check({.label = generic::format_label(weight.qtype) + ' ' + policy.name + ' ' +
                           kOpNames[static_cast<int>(op)] + " [" + std::to_string(weight.n) + ',' +
                           std::to_string(weight.k) + ']',
                  .outputs   = {rows},
                  .run       = run,
                  .reference = [&](std::int32_t t) { return reference_tokens(problem, weight, t); },
                  .same_bytes = same_bytes});
}

// A fused input projection: `launch` writes the outputs, of the rows given, in a workspace of
// `workspace_bytes`.
int check_projection(
    std::string label, std::int32_t hidden, std::vector<std::int32_t> outputs,
    const std::function<std::size_t(std::int32_t)>& workspace_bytes,
    const std::function<void(const Tensor&, std::vector<Tensor>&, WorkspaceArena&)>& launch,
    std::function<std::int32_t(std::int32_t)> reference, bool same_bytes) {
    const DeviceBuffer x = to_device(activation(hidden, kWide, 17));
    const auto run       = [&](std::int32_t offset, std::int32_t tokens) -> Outputs {
        std::vector<DeviceBuffer> stores;
        std::vector<Tensor> tensors;
        for (const std::int32_t rows : outputs) {
            stores.emplace_back(static_cast<std::size_t>(rows) * tokens * 2);
            tensors.push_back(columns(stores.back(), rows, 0, tokens));
        }
        DeviceArena workspace(std::max<std::size_t>(workspace_bytes(tokens), 256));
        launch(columns(x, hidden, offset, tokens), tensors, workspace);
        cuda_check(cudaDeviceSynchronize(), "run");
        Outputs host;
        for (const DeviceBuffer& store : stores) {
            host.push_back(from_device<std::uint16_t>(store, store.bytes / 2));
        }
        return host;
    };
    return check({.label      = std::move(label),
                  .outputs    = outputs,
                  .run        = run,
                  .reference  = std::move(reference),
                  .same_bytes = same_bytes});
}

// A shape with kernels of its own, in the op that has them; `a16` whether its 16-bit ones add a
// token up alike in calls of any width.
struct Registered {
    QType qtype;
    Shape shape;
    Op op;
    bool a16;
};

constexpr Registered kRegistered[] = {
    {QType::NVFP4, {14336, 5120}, Op::Store, true},
    {QType::NVFP4, {16384, 5120}, Op::Store, true},
    {QType::NVFP4, {34816, 5120}, Op::SwiGlu, true},
    {QType::NVFP4, {5120, 6144}, Op::Add, true},
    {QType::NVFP4, {5120, 17408}, Op::Add, true},
    {QType::FP8_E4M3FN_ROW_BF16, {14336, 5120}, Op::Store, false},
    {QType::FP8_E4M3FN_ROW_BF16, {16384, 5120}, Op::Store, false},
    {QType::FP8_E4M3FN_ROW_BF16, {34816, 5120}, Op::SwiGlu, false},
    {QType::FP8_E4M3FN_ROW_BF16, {5120, 6144}, Op::Add, false},
    {QType::FP8_E4M3FN_ROW_BF16, {5120, 17408}, Op::Add, false},
    {QType::Q8_G32_FP16, {12288, 2048}, Op::SwiGlu, false},
    {QType::Q8_G32_FP16, {34816, 5120}, Op::SwiGlu, false},
    {QType::Q8_G32_FP16, {2048, 4096}, Op::Add, true},
    {QType::Q8_G32_FP16, {2048, 6144}, Op::Add, false},
    {QType::Q8_G32_FP16, {5120, 6144}, Op::Add, false},
    {QType::Q4_G64_FP16, {34816, 5120}, Op::SwiGlu, false},
    {QType::Q5_G64_FP16, {5120, 6144}, Op::Add, false},
    {QType::BF16, {5120, 6144}, Op::Add, false},
};

// Whether the policy has the shapes of `qtype` multiply quantized activations here, whose kernels
// add a token up alike in calls of any width.
bool quantizes(QType qtype, ops::LinearPolicy policy) {
    if (policy == ops::LinearPolicy::A16Only || qtype == QType::BF16) return false;
    return qtype != QType::FP8_E4M3FN_ROW_BF16 || ops::detail::fp8_a8_allowed(policy);
}

int check_projections(int& cases) {
    int failures = 0;
    // One parent: attention's q, gate, k and v, and the Gated DeltaNet's qkv and z.
    for (const QType qtype :
         {QType::NVFP4, QType::FP8_E4M3FN_ROW_BF16, QType::Q8_G32_FP16, QType::BF16}) {
        if (!qtype_runs(qtype, "the input projections")) continue;
<<<<<<< HEAD
        const bool narrow         = qtype == QType::Q8_G32_FP16; // the 35B's: 2048 values
        const std::int32_t hidden = narrow ? 2048 : 5120;
        const std::int32_t head   = narrow ? 4096 : 6144;
        const std::int32_t small  = narrow ? 512 : 1024;
        const std::int32_t attn_n = 2 * (head + small);
        const std::int32_t gdn_n  = narrow ? 12288 : 16384;
        const DeviceWeight attn   = weight_of(qtype, attn_n, hidden);
        const std::string format  = generic::format_label(qtype);
        for (const auto& [policy, name] : policies(qtype)) {
            const bool same = registered_invariant(qtype, policy);
            run_check(
                {.label   = format + ' ' + name + " attention input",
                 .hidden  = hidden,
                 .outputs = {head, head, small, small},
                 .reference =
                     [&, policy](std::int32_t t) {
                         return projection_reference(attn.weight, policy, t);
                     },
                 .workspace_bytes =
                     [&, policy](std::int32_t t) {
                         return ops::attn_input_proj_workspace_capacity_bytes(qtype, attn_n, hidden,
                                                                              policy, t, t);
                     },
                 .launch =
                     [&, policy](const Tensor& x, std::vector<Tensor>& out, WorkspaceArena& ws) {
                         ops::attn_input_proj(x, attn.weight, out[0], out[1], out[2], out[3],
                                              policy, ws, nullptr);
                     }},
                same);
            if (qtype == QType::BF16) continue; // no such parent
            const DeviceWeight gdn = weight_of(qtype, gdn_n, hidden);
            run_check(
                {.label   = format + ' ' + name + " GDN input",
                 .hidden  = hidden,
                 .outputs = {gdn_n - head, head},
                 .reference =
                     [&, policy](std::int32_t t) {
                         return projection_reference(gdn.weight, policy, t);
                     },
                 .workspace_bytes =
                     [&, policy](std::int32_t t) {
                         return ops::gdn_input_proj_workspace_capacity_bytes(qtype, gdn_n, hidden,
                                                                             policy, t, t);
                     },
                 .launch =
                     [&, policy](const Tensor& x, std::vector<Tensor>& out, WorkspaceArena& ws) {
                         ops::gdn_input_proj(x, gdn.weight, out[0], out[1], policy, ws, nullptr);
                     }},
                same);
=======
        const bool q8                = qtype == QType::Q8_G32_FP16; // the 35B's, of 2048 values
        const std::int32_t hidden    = q8 ? 2048 : 5120;
        const std::int32_t wide      = q8 ? 4096 : 6144;
        const std::int32_t narrow    = q8 ? 512 : 1024;
        const DeviceWeight attention = weight_of(qtype, 2 * (wide + narrow), hidden);
        // No Gated DeltaNet parent is BF16.
        const DeviceWeight gdn = weight_of(qtype, q8 ? 12288 : 16384, hidden);
        for (const Policy policy : policies(qtype)) {
            const bool same      = quantizes(qtype, policy.value) || q8 || qtype == QType::NVFP4;
            const auto label     = generic::format_label(qtype) + ' ' + policy.name;
            const auto reference = [policy](const Weight& w) {
                return [&w, policy](std::int32_t t) {
                    return reference_tokens(
                        {w.qtype, policy.value, w.n, w.k, generic::Epilogue::Store}, w, t);
                };
            };
            failures += check_projection(
                label + " attention input", hidden, {wide, wide, narrow, narrow},
                [&](std::int32_t t) {
                    return ops::attn_input_proj_workspace_capacity_bytes(
                        qtype, attention.weight.n, hidden, policy.value, t, t);
                },
                [&](const Tensor& in, std::vector<Tensor>& out, WorkspaceArena& ws) {
                    ops::attn_input_proj(in, attention.weight, out[0], out[1], out[2], out[3],
                                         policy.value, ws, nullptr);
                },
                reference(attention.weight), same);
            ++cases;
            if (qtype == QType::BF16) continue;
            failures += check_projection(
                label + " GDN input", hidden, {gdn.weight.n - wide, wide},
                [&](std::int32_t t) {
                    return ops::gdn_input_proj_workspace_capacity_bytes(qtype, gdn.weight.n, hidden,
                                                                        policy.value, t, t);
                },
                [&](const Tensor& in, std::vector<Tensor>& out, WorkspaceArena& ws) {
                    ops::gdn_input_proj(in, gdn.weight, out[0], out[1], policy.value, ws, nullptr);
                },
                reference(gdn.weight), same);
            ++cases;
>>>>>>> fable/join
        }
    }
    // The Q8 parents without a gate.
    for (const std::int32_t hidden : {2048, 5120}) {
        const DeviceWeight qkv = weight_of(QType::Q8_G32_FP16, 6144, hidden);
        failures += check_projection(
            "q8 a16 q, k, v of " + std::to_string(hidden), hidden, {4096, 1024, 1024},
            [](std::int32_t) { return std::size_t{0}; },
            [&](const Tensor& in, std::vector<Tensor>& out, WorkspaceArena&) {
                ops::attn_input_proj(in, qkv.weight, out[0], out[1], out[2], nullptr);
            },
            [](std::int32_t) { return kWide; }, false);
        ++cases;
    }
    // The 27B's Q4 and Q5 parents.
    const DeviceWeight qk = weight_of(QType::Q4_G64_FP16, 7168, 5120);
    const DeviceWeight gv = weight_of(QType::Q5_G64_FP16, 7168, 5120);
<<<<<<< HEAD
    run_check({.label     = "q4, q5 attention input",
               .hidden    = 5120,
               .outputs   = {6144, 6144, 1024, 1024},
               .reference = [](std::int32_t) { return kProjectionTokens; },
               .workspace_bytes =
                   [](std::int32_t t) {
                       return ops::attn_input_proj_pair_workspace_capacity_bytes(t, t);
                   },
               .launch =
                   [&](const Tensor& x, std::vector<Tensor>& out, WorkspaceArena& ws) {
                       ops::attn_input_proj(x, qk.weight, gv.weight, out[0], out[1], out[2], out[3],
                                            ws, nullptr);
                   }},
              true);
    const DeviceWeight qk4 = weight_of(QType::Q4_G64_FP16, 4096, 5120);
    const DeviceWeight vz  = weight_of(QType::Q5_G64_FP16, 12288, 5120);
    run_check(
        {.label     = "q4, q5 GDN input",
         .hidden    = 5120,
         .outputs   = {10240, 6144},
         .reference = [](std::int32_t) { return kProjectionTokens; },
         .workspace_bytes =
             [](std::int32_t t) { return ops::gdn_input_proj_pair_workspace_capacity_bytes(t, t); },
         .launch =
             [&](const Tensor& x, std::vector<Tensor>& out, WorkspaceArena& ws) {
                 ops::gdn_input_proj(x, qk4.weight, vz.weight, out[0], out[1], ws, nullptr);
             }},
        true);
=======
    failures += check_projection(
        "q4, q5 attention input", 5120, {6144, 6144, 1024, 1024},
        [](std::int32_t t) { return ops::attn_input_proj_pair_workspace_capacity_bytes(t, t); },
        [&](const Tensor& in, std::vector<Tensor>& out, WorkspaceArena& ws) {
            ops::attn_input_proj(in, qk.weight, gv.weight, out[0], out[1], out[2], out[3], ws,
                                 nullptr);
        },
        [](std::int32_t) { return kWide; }, true);
    const DeviceWeight gdn_qk = weight_of(QType::Q4_G64_FP16, 4096, 5120);
    const DeviceWeight gdn_vz = weight_of(QType::Q5_G64_FP16, 12288, 5120);
    failures += check_projection(
        "q4, q5 GDN input", 5120, {10240, 6144},
        [](std::int32_t t) { return ops::gdn_input_proj_pair_workspace_capacity_bytes(t, t); },
        [&](const Tensor& in, std::vector<Tensor>& out, WorkspaceArena& ws) {
            ops::gdn_input_proj(in, gdn_qk.weight, gdn_vz.weight, out[0], out[1], ws, nullptr);
        },
        [](std::int32_t) { return kWide; }, true);
    cases += 2;
>>>>>>> fable/join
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
            if (!generic::supports(stored.weight)) continue;
            for (const Policy policy : policies(qtype)) {
                for (const Op op : {Op::Store, Op::Add, Op::SwiGlu, Op::GeGlu}) {
                    failures += check_linear(stored.weight, op, policy);
                    ++cases;
                }
            }
        }
    }
    for (const Registered& r : kRegistered) {
        if (!qtype_runs(r.qtype, "a registered shape")) continue;
        const DeviceWeight stored = weight_of(r.qtype, r.shape.rows, r.shape.k);
        for (const Policy policy : policies(r.qtype)) {
            failures += check_linear(stored.weight, r.op, policy,
                                     r.a16 || quantizes(r.qtype, policy.value));
            ++cases;
        }
    }
    failures += check_projections(cases);
    std::cout << (failures == 0 ? "OK: " : "FAIL: ") << cases << " cases, " << failures
              << " failures\n";
    return failures == 0 ? 0 : 1;
}
