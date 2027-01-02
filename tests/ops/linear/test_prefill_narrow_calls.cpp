// A prefill's narrow call (ninferno/ops/prefill_routes.h, prefill_route_tokens): what is left of a
// prompt for its last call can be 1 to 16 tokens, and each of them gets the bytes the wide call
// would have given it that held it too. Every format under every activation policy it has, stored,
// added and gated, on a shape of the generic path with tiles for a part of the board and on one
// with more than it holds at once. Then the gate and up projection of a GGUF layer, two weights
// whose products a pair of launches multiplies.
//
// Two kernels are the exception, for they split K by the call (route_is_token_invariant): ggml's
// matrix kernel by the tiles of the piece it runs, and the ring tile, which takes the calls that
// one pass of it holds, by its columns, eight at least. A narrow call is a tile the board may fill
// with more columns, and its tokens have the bytes of the call that fills it.
//
// Then the 16-bit weights that leave the band's staged tile for the register MMA's, of few rows or
// of a short K (few_rows_route, staged_rule): there a token has the same bytes in a call of any
// width up to a chunk's 4,096.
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
#include "ninferno/ops/segmented_projection.h"
#include "ops/direct_bf16_weight.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_table.h"
#include "ops/linear/fp8/fp8_format.h"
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

// Gemma 4 E4B's per-layer input, its gate and its projection, the rows of a Gated DeltaNet's
// control, and a K on each side of the shortest one that is split.
constexpr Shape kSmallBf16[] = {{256, 2560}, {2560, 256}, {32, 4096},
                                {48, 5120},  {256, 640},  {256, 448}};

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

// The columns the activations here hold, and those of a wide call; of a chunk, the widest there is.
constexpr std::int32_t kWide = 300, kChunk = 4096;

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
    // The columns of its activations: past kWide its wide calls are compared too.
    std::int32_t widest = kWide;
};

// A whole column tile of ggml's matrix kernel or of the ring's, or on Volta the widest call of the
// HMMA kernel; of the other routes any call.
std::int32_t reference_tokens(const generic::Problem& problem, const Weight& weight,
                              std::int32_t tokens) {
    const generic::Route route = generic::select_route(problem, weight, tokens, true);
    if (route.family == generic::Family::RingMma) {
        return generic::ring_columns(route.schedule, tokens);
    }
    if (!device_class().features.mma_tensor && route.family == generic::Family::RegisterMma &&
        generic::select_route(problem, weight, kWide, true).family == generic::Family::TiledMma) {
        return generic::kVoltaHmmaMaxTokens;
    }
    if (route.family != generic::Family::GgmlMmq) return kWide;
    return generic::mmq_column_width(device_class(), problem, tokens);
}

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
        compare(layer.widest - 1, 1);
        for (const std::int32_t tokens : {32, 33, 64, 65, 128, 1024}) {
            if (layer.widest <= kWide) break;
            compare(0, tokens);
            compare(layer.widest - tokens, tokens);
        }
    } catch (const std::exception& error) {
        std::cerr << "THROWS " << layer.label << ": " << error.what() << '\n';
        ++failures;
    }
    if (generic::route_demotion_count() != demotions) {
        std::cerr << layer.label << ": a call did not get the workspace of its route\n";
        ++failures;
    }
    if (failures == 0) {
        std::cout << layer.label << ": 1 to 17 tokens "
                  << (layer.same_bytes ? "as in " + std::to_string(layer.reference(1)) : "run")
                  << '\n';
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
int check_linear(const Weight& weight, Op op, Policy policy, bool same_bytes = true,
                 std::int32_t widest = kWide) {
    const bool gated        = op == Op::SwiGlu || op == Op::GeGlu;
    const std::int32_t rows = gated ? weight.n / 2 : weight.n;
    const generic::Problem problem{weight.qtype, policy.value, rows, weight.k,
                                   gated           ? generic::Epilogue::SwiGlu
                                   : op == Op::Add ? generic::Epilogue::AddResidual
                                                   : generic::Epilogue::Store};
    const DeviceBuffer x = to_device(activation(weight.k, widest, 11));
    const auto residual  = activation(rows, widest, 13);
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
                  .outputs = {rows},
                  .run     = run,
                  .reference =
                      [&](std::int32_t t) {
                          const std::int32_t whole = reference_tokens(problem, weight, t);
                          return whole == kWide ? widest : whole;
                      },
                  .same_bytes = same_bytes,
                  .widest     = widest});
}

// segmented_swiglu of a gate and an up projection of the format, each a weight of its own.
int check_gated_pair(QType qtype, Shape shape, Policy policy, bool gelu) {
    const DeviceWeight gate = weight_of(qtype, shape.rows, shape.k);
    const DeviceWeight up   = weight_of(qtype, shape.rows, shape.k);
    ops::SegmentedProjectionWeights weights;
    weights.slices.push_back({gate.weight, 0, shape.rows, policy.value});
    weights.slices.push_back({up.weight, 0, shape.rows, policy.value});
    const DeviceBuffer x = to_device(activation(shape.k, kWide, 19));
    const auto run       = [&](std::int32_t offset, std::int32_t tokens) -> Outputs {
        const DeviceBuffer out(static_cast<std::size_t>(shape.rows) * tokens * 2);
        Tensor tout = columns(out, shape.rows, 0, tokens);
        DeviceArena workspace(std::max<std::size_t>(
            ops::segmented_swiglu_workspace_capacity_bytes(weights, tokens, tokens), 256));
        ops::segmented_swiglu(columns(x, shape.k, offset, tokens), weights, gelu, tout, workspace,
                                    nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        return {from_device<std::uint16_t>(out, out.bytes / 2)};
    };
    const generic::Problem half{qtype, policy.value, shape.rows, shape.k, generic::Epilogue::Store};
    return check(
        {.label = generic::format_label(qtype) + ' ' + policy.name + (gelu ? " geglu" : " swiglu") +
                  " of two weights [" + std::to_string(shape.rows) + ',' + std::to_string(shape.k) +
                  ']',
         .outputs   = {shape.rows},
         .run       = run,
         .reference = [&](std::int32_t t) { return reference_tokens(half, gate.weight, t); }});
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
    {QType::NVFP4, {14336, 5120}, Op::Store, false},
    {QType::NVFP4, {16384, 5120}, Op::Store, false},
    {QType::NVFP4, {34816, 5120}, Op::SwiGlu, true},
    {QType::NVFP4, {5120, 6144}, Op::Add, true},
    {QType::NVFP4, {5120, 17408}, Op::Add, true},
    {QType::FP8_E4M3FN_ROW_BF16, {14336, 5120}, Op::Store, false},
    {QType::FP8_E4M3FN_ROW_BF16, {16384, 5120}, Op::Store, false},
    {QType::FP8_E4M3FN_ROW_BF16, {34816, 5120}, Op::SwiGlu, false},
    {QType::FP8_E4M3FN_ROW_BF16, {5120, 6144}, Op::Add, false},
    {QType::FP8_E4M3FN_ROW_BF16, {5120, 17408}, Op::Add, false},
    {QType::FP8_E4M3FN_ROW_F32, {14336, 5120}, Op::Store, false},
    {QType::FP8_E4M3FN_ROW_F32, {16384, 5120}, Op::Store, false},
    {QType::FP8_E4M3FN_ROW_F32, {34816, 5120}, Op::SwiGlu, false},
    {QType::FP8_E4M3FN_ROW_F32, {5120, 6144}, Op::Add, false},
    {QType::FP8_E4M3FN_ROW_F32, {5120, 17408}, Op::Add, false},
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
    return !ops::detail::fp8_row_scaled(qtype) || ops::detail::fp8_a8_allowed(policy);
}

int check_projections(int& cases) {
    int failures = 0;
    // One parent: attention's q, gate, k and v, and the Gated DeltaNet's qkv and z.
    for (const QType qtype : {QType::NVFP4, QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_ROW_F32,
                              QType::Q8_G32_FP16, QType::BF16}) {
        if (!qtype_runs(qtype, "the input projections")) continue;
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
    for (const Shape shape : kSmallBf16) {
        const DeviceWeight stored = weight_of(QType::BF16, shape.rows, shape.k);
        for (const Op op : {Op::Store, Op::Add}) {
            failures +=
                check_linear(stored.weight, op, {ops::LinearPolicy::A16Only, "a16"}, true, kChunk);
            ++cases;
        }
    }
    for (const QType qtype : {QType::GGML_Q4_K, QType::GGML_Q6_K, QType::GGML_IQ2_S,
                              QType::GGML_Q4_1, QType::Q8_G32_FP16}) {
        for (const Policy policy : policies(qtype)) {
            for (const bool gelu : {false, true}) {
                failures += check_gated_pair(qtype, {4096, 3840}, policy, gelu);
                ++cases;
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
