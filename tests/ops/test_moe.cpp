// The generic MoE Op (ninferno/ops/moe.h) against an FP64 oracle over random geometries: expert
// count, top-k, hidden and expert widths, every expert weight format, both scorings, with and
// without renormalization, scales and biases, all three activations, both gate/up row orders, a
// shared expert with and without its gate, both epilogues, decode, streaming and prefill widths.
// Then the route contract: under the prefill profile a token's bytes do not depend on its call,
// on the default routes and on the plans a route table gives (narrower jobs included), but for a
// shared expert whose short calls have a kernel of their own (prefill_widths.h).
//
// The oracle evaluates the formula in FP64 from the exact stored-weight decode and rounds where
// the Op's contract rounds (the activation product and each expert's output to BF16; the shared
// expert as the generic projection path stores it). A token whose k-th and (k+1)-th selection
// ranks are closer than a float's resolution is a near-tie the FP32 router may break either way;
// it is counted and not compared.
#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/kernel_recording.h"
#include "core/sha256.h"
#include "core/ggml_frag.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "core/weight_walk.h"
#include "models/common/expert_cache.h"
#include "ninferno/ops/inkling2.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/route_table.h"
#include "ninferno/ops/weight_input.h"
#include "ops/common/native_nvfp4.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/prefill_widths.h"
#include "ops/host_moe/expert_fetch.h"
#include "ops/host_moe/host_moe.h"
#include "ops/moe/moe_internal.h"
#include "ops/moe/moe_shared_gate.h"
#include "ops/quantized_weight.h"
#include "support/temp_dir.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <thread>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

using namespace ninferno;
namespace qw = ninferno::test::quantized_weight;

// The Volta down-stage rule from its facts, apart from the production predicate (down_r8_rule):
// a build without tensor mma.sync, and the down bank admitted to R8 at T and at its widest call.
bool expect_down_r8(const ops::MoeWeights& w, std::int32_t t) {
    namespace moe = ops::detail::moe;
    return !build_features().mma_tensor && moe::r8_admits(w, w.down, t) &&
           moe::r8_admits(w, w.down, moe::kR8Tokens);
}

// The widths whose tokens the SIMT router routes: R8 at every one of them, a token's bytes a
// one-token call's. Past them the gate/up's rule from its numbers, apart from the production
// predicate (gate_up_r8_rule): at most two and a half slots an expert on average, one and a quarter
// for Q4_0, four for Q4_K, Q5_K and Q5_1, any number without tensor mma.sync.
constexpr std::int32_t kDecodeWidth = 8;
// The widest call the R8 tests run: under a wide tile's 64 tokens, so that every layer's default
// plan there is a streaming one, with R8 or not.
constexpr std::int32_t kWideR8 = 63;

bool expect_gate_up_r8(QType gate_up, std::int32_t experts, std::int32_t top_k, std::int32_t t) {
    const bool dear =
        gate_up == QType::GGML_Q4_K || gate_up == QType::GGML_Q5_K || gate_up == QType::GGML_Q5_1;
    const std::int32_t quarters = gate_up == QType::GGML_Q4_0 ? 5 : dear ? 16 : 10;
    return t <= kDecodeWidth || !build_features().mma_tensor || 4 * t * top_k <= quarters * experts;
}

bool cuda_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e)); }
}

std::uint16_t to_bf16(double v) {
    const float f = static_cast<float>(v);
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

double from_bf16(std::uint16_t h) {
    const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

double round_bf16(double v) { return from_bf16(to_bf16(v)); }

// A host matrix in one format and its device copy.
struct Matrix {
    QType qtype{};
    std::int32_t n = 0, k = 0;
    qw::PackedWeight packed;
    std::vector<std::uint16_t> bf16;
    DeviceBuffer device;
    Weight weight{};
    // NVFP4 quantized against a divisor per `divisor_rows` rows (split_divisors), not the 16 of
    // the whole plane.
    std::vector<float> divisors;
    std::int32_t divisor_rows = 0;

    double at(std::int32_t r, std::int32_t c) const {
        if (qtype == QType::BF16) return from_bf16(bf16[static_cast<std::size_t>(r) * k + c]);
        const double v = qw::logical_weight_fp64(packed, r, c);
        return divisors.empty() ? v : v * 16.0 / divisors[static_cast<std::size_t>(r / divisor_rows)];
    }
};

// An NVFP4 plane stacked from separately quantized matrices of `rows` rows each (one per expert,
// as a published checkpoint's weight_scale_2): a divisor word per matrix after the scale plane,
// `rows` any multiple of 8 (Nemotron 3.5's 1856-row experts end inside a 128-row scale tile).
void split_divisors(Matrix& m, std::int32_t rows, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(8.0F, 32.0F);
    m.divisor_rows = rows;
    m.divisors.resize(static_cast<std::size_t>(m.n / rows));
    for (auto& d : m.divisors) d = u(rng);
    auto bytes        = m.packed.payload;
    const auto offset = (bytes.size() + 3) / 4 * 4;
    bytes.resize(offset + m.divisors.size() * sizeof(float));
    std::memcpy(bytes.data() + offset, m.divisors.data(), m.divisors.size() * sizeof(float));
    m.device = DeviceBuffer(bytes.size());
    m.device.copy_from_host(bytes.data(), bytes.size());
    m.weight                     = m.packed.device_weight(m.device.p);
    m.weight.payload_bytes       = bytes.size();
    m.weight.weight_divisors     = static_cast<const std::uint8_t*>(m.device.p) + offset;
    m.weight.weight_divisor_rows = rows;
}

Matrix make_matrix(QType qtype, std::int32_t n, std::int32_t k, std::uint32_t seed,
                   double sd = 0.05, int mx_shift = 0) {
    Matrix m;
    m.qtype = qtype;
    m.n     = n;
    m.k     = k;
    if (qtype == QType::BF16) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> normal(0.0, sd);
        m.bf16.resize(static_cast<std::size_t>(n) * k);
        for (auto& v : m.bf16) v = to_bf16(normal(rng));
        m.device = DeviceBuffer(m.bf16.size() * 2);
        m.device.copy_from_host(m.bf16.data(), m.device.bytes);
        Weight w{};
        w.qtype  = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.qdata = w.payload = m.device.p;
        w.payload_bytes     = m.device.bytes;
        w.n = w.shape[0] = w.padded_shape[0] = n;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim   = 2;
        m.weight = w;
        return m;
    }
    qw::PatternedWeightOptions options;
    if (qtype == QType::NVFP4) {
        options.weight_scale_divisor = 16.0F;
        options.input_scale_divisor  = 1.0F;
    } else if (qtype != QType::FP8_E4M3FN_ROW_BF16 && qtype != QType::MXFP4 &&
               qtype != QType::FP8_E4M3FN_ROW_F32 && !u4_zp_group(qtype) &&
               !is_ggml_block(qtype)) {
        options.row_split_scale = qw::RowSplitScalePattern::Small;
    }
    options.mxfp4_exponent_shift = mx_shift;
    m.packed = qw::make_patterned_weight(qtype, n, k, seed, options);
    m.device = DeviceBuffer(m.packed.payload.size());
    m.device.copy_from_host(m.packed.payload.data(), m.device.bytes);
    m.weight = m.packed.device_weight(m.device.p);
    return m;
}

struct Vector {
    std::vector<double> values;
    DeviceBuffer device;
    Tensor tensor;
};

Vector make_vector(std::int64_t n, std::uint32_t seed, bool bf16, double lo, double hi) {
    Vector v;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(lo, hi);
    v.values.resize(static_cast<std::size_t>(n));
    if (bf16) {
        std::vector<std::uint16_t> words(v.values.size());
        for (std::size_t i = 0; i < words.size(); ++i) {
            words[i]    = to_bf16(u(rng));
            v.values[i] = from_bf16(words[i]);
        }
        v.device = DeviceBuffer(words.size() * 2);
        v.device.copy_from_host(words.data(), v.device.bytes);
        v.tensor = Tensor(v.device.p, DType::BF16, {static_cast<std::int32_t>(n)});
    } else {
        std::vector<float> words(v.values.size());
        for (std::size_t i = 0; i < words.size(); ++i) {
            words[i]    = static_cast<float>(u(rng));
            v.values[i] = words[i];
        }
        v.device = DeviceBuffer(words.size() * 4);
        v.device.copy_from_host(words.data(), v.device.bytes);
        v.tensor = Tensor(v.device.p, DType::FP32, {static_cast<std::int32_t>(n)});
    }
    return v;
}

struct Case {
    std::string label;
    std::int32_t experts, top_k, hidden, inter, shared_inter;
    QType gate_up, down;
    ops::MoeConfig config;
    QType shared_format = QType::Q8_G32_FP16;
    std::optional<QType> shared_up_format; // the up rows in a format of their own (shared_up)
    ops::LinearPolicy shared_policy = ops::LinearPolicy::A16Only;
    ops::LinearPolicy expert_policy = ops::LinearPolicy::A16Only;
    bool router_bias, selection_bias, expert_scale, expert_bias, shared_gate;
    ops::MoeEpilogue epilogue;
    // NVFP4 banks of a divisor per expert matrix (split_divisors).
    bool split_divisors = false;
    // Columns of the gate/up bank past H: a bank zero-padded to a block multiple (moe.h). The
    // test's padded columns hold random codes, so only a zero-widened input leaves them inert.
    std::int32_t input_pad = 0;
    // MXFP4 banks: added to the E8M0 block scales (see PatternedWeightOptions).
    int mx_shift = 0;
    bool frag_experts = false;
    // The up rows in a bank of their own format (MoeWeights::up); gate_up is then the gates'.
    std::optional<QType> up;
};

struct Layer {
    Matrix router, gate_up, up, down, shared_gate_up, shared_up, shared_down, shared_gate;
    Vector router_bias, selection_bias, expert_scale, gate_up_bias, down_bias;
    ops::MoeWeights weights;
    bool has_router_bias = false, has_selection_bias = false, has_expert_scale = false,
         has_expert_bias = false, has_shared = false, has_shared_gate = false;
};

bool relu2(const Case& c) { return c.config.activation == ops::MoeActivation::Relu2; }

Layer make_layer(const Case& c, std::uint32_t seed) {
    Layer l;
    const auto E = c.experts, H = c.hidden, F = c.inter;
    const int sets = relu2(c) || c.up ? 1 : 2; // a non-gated expert has up rows only
    if (c.up) { l.up = make_matrix(*c.up, E * F, H + c.input_pad, seed + 15, 0.05); }
    l.router  = make_matrix(QType::BF16, E, H, seed + 1, 0.08);
    l.gate_up = make_matrix(c.gate_up, E * sets * F, H + c.input_pad, seed + 2, 0.05, c.mx_shift);
    l.down    = make_matrix(c.down, E * H, F, seed + 3, 0.05, c.mx_shift);
    if (c.frag_experts) {
        // Only the device sees the permutation. Matrix::at still decodes
        // the original stored planes for the FP64 reference.
        for (auto* m : {&l.gate_up, &l.up, &l.down}) {
            if (m->n == 0 || !ggml_frag_format(m->qtype)) { continue; }
            auto bytes        = m->packed.payload;
            const auto stride = m->packed.code_plane_bytes / m->n;
            for (int r = 0; r < m->n; ++r) {
                ggml_frag_row(m->qtype, m->k, m->packed.payload.data() + r * stride,
                              bytes.data() + r * stride, true);
            }
            m->device.copy_from_host(bytes.data(), bytes.size());
            m->weight.layout = QuantLayout::GgmlFrag;
        }
    }
    if (c.split_divisors) {
        split_divisors(l.gate_up, F, seed + 12); // gate and up quantized apart
        split_divisors(l.down, H, seed + 13);
    }
    l.weights.router  = l.router.weight;
    l.weights.gate_up = l.gate_up.weight;
    if (c.up) { l.weights.up = l.up.weight; }
    l.weights.down    = l.down.weight;
    l.weights.expert_policy = c.expert_policy;
    if ((l.has_router_bias = c.router_bias)) {
        l.router_bias = make_vector(E, seed + 4, true, -0.2, 0.2);
        l.weights.router_bias = l.router_bias.tensor;
    }
    if ((l.has_selection_bias = c.selection_bias)) {
        l.selection_bias = make_vector(E, seed + 5, false, -0.05, 0.05);
        l.weights.selection_bias = l.selection_bias.tensor;
    }
    if ((l.has_expert_scale = c.expert_scale)) {
        l.expert_scale = make_vector(E, seed + 6, false, 0.5, 1.5);
        l.weights.expert_scale = l.expert_scale.tensor;
    }
    if ((l.has_expert_bias = c.expert_bias)) {
        l.gate_up_bias = make_vector(static_cast<std::int64_t>(E) * sets * F, seed + 7, true, -0.5, 0.5);
        l.down_bias    = make_vector(static_cast<std::int64_t>(E) * H, seed + 8, false, -0.5, 0.5);
        l.weights.gate_up_bias = l.gate_up_bias.tensor;
        l.weights.down_bias    = l.down_bias.tensor;
    }
    if ((l.has_shared = c.shared_inter > 0)) {
        const int stacked = c.shared_up_format || relu2(c) ? 1 : 2;
        l.shared_gate_up  = make_matrix(c.shared_format, stacked * c.shared_inter, H, seed + 9);
        l.shared_down     = make_matrix(c.shared_format, H, c.shared_inter, seed + 10);
        if (c.shared_up_format) {
            l.shared_up         = make_matrix(*c.shared_up_format, c.shared_inter, H, seed + 14);
            l.weights.shared_up = l.shared_up.weight;
        }
        l.weights.shared_gate_up = l.shared_gate_up.weight;
        l.weights.shared_down    = l.shared_down.weight;
        l.weights.shared_policy  = c.shared_policy;
        if ((l.has_shared_gate = c.shared_gate)) {
            l.shared_gate         = make_matrix(QType::BF16, 1, H, seed + 11, 0.1);
            l.weights.shared_gate = l.shared_gate.weight;
        }
    }
    return l;
}

double act(const ops::MoeConfig& c, double g, double u) {
    switch (c.activation) {
    case ops::MoeActivation::GeGluTanh:
        return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    case ops::MoeActivation::ClampedSwiGlu: {
        const double gc = std::min(g, static_cast<double>(c.limit));
        const double uc = std::clamp(u, -static_cast<double>(c.limit), static_cast<double>(c.limit));
        return (uc + 1.0) * gc / (1.0 + std::exp(-c.alpha * gc));
    }
    case ops::MoeActivation::Relu2: // non-gated: u only
        return g > 0.0 ? g * g : 0.0;
    case ops::MoeActivation::Situ:
        return c.alpha * std::tanh(g / c.alpha) / (1.0 + std::exp(-g)) * c.limit *
               std::tanh(u / c.limit);
    case ops::MoeActivation::SwiGlu:
        break;
    }
    return g / (1.0 + std::exp(-g)) * u;
}

// The product of two halves in two launches: the gate's part of the activation is stored in BF16
// before the up's multiplies it (Stage::Half).
double act_halves(const ops::MoeConfig& c, double g, double u) {
    double gate = g / (1.0 + std::exp(-g)), up = u;
    switch (c.activation) {
    case ops::MoeActivation::GeGluTanh:
        gate = act(c, g, 1.0);
        break;
    case ops::MoeActivation::ClampedSwiGlu:
        gate = act(c, g, 0.0);
        up   = std::clamp(u, -static_cast<double>(c.limit), static_cast<double>(c.limit)) + 1.0;
        break;
    case ops::MoeActivation::Situ:
        gate = c.alpha * std::tanh(g / c.alpha) / (1.0 + std::exp(-g));
        up   = c.limit * std::tanh(u / c.limit);
        break;
    default:
        break;
    }
    return round_bf16(gate) * up;
}

// fn(0) .. fn(n - 1) on the host's threads: the oracle's products are most of this test's time, and
// the device waits for them.
template <class Fn>
void parallel_for(int n, const Fn& fn) {
    const int threads =
        std::min(n, static_cast<int>(std::max(1U, std::thread::hardware_concurrency())));
    std::atomic<int> next{0};
    const auto work = [&] {
        for (int i = next++; i < n; i = next++) fn(i);
    };
    std::vector<std::thread> others;
    for (int i = 1; i < threads; ++i) others.emplace_back(work);
    work();
    for (std::thread& t : others) t.join();
}

double dot(const Matrix& m, std::int32_t row, const std::vector<double>& x) {
    double s = 0.0;
    for (std::int32_t c = 0; c < m.k; ++c) s += m.at(row, c) * x[static_cast<std::size_t>(c)];
    return s;
}

// FP64 reference of one token; returns false for a near-tie selection.

// An A8 grouped stage's activation (the generic path's R8 quantization, w4a8_quantize_block), in
// the same FP32 operations on the stage's BF16 input: per 32 values s = amax/127 and q =
// rint(v * (127/amax)) clamped to [-127, 127]; the stage computes with q*s.
// E4M3 (round to nearest even, saturating at 448) of a finite float: 3 mantissa bits from 2^-6
// up, subnormal steps of 2^-9 below.
double e4m3_rne(float v) {
    const float a = std::fabs(v);
    if (a == 0.0F) return 0.0;
    int e = 0;
    std::frexp(a, &e); // a = m * 2^e, m in [0.5, 1)
    const int exponent = std::max(e - 1, -6);
    const float step   = std::ldexp(1.0F, exponent - 3);
    const float q      = std::min(448.0F, std::nearbyint(a / step) * step);
    return v < 0.0F ? -static_cast<double>(q) : static_cast<double>(q);
}

// The MXFP8 activation of the MXFP4 banks' block-scaled MMA (launch_moe_mx8_quantize): per 32
// values the smallest power of two 2^e with amax / 2^e <= 448 (the float exponent of amax / 448,
// one up unless a power of two), codes E4M3(v * 2^-e); the stage computes with code * 2^e.
std::vector<double> quantized_mx8(const std::vector<double>& v) {
    std::vector<double> out(v.size());
    for (std::size_t base = 0; base + 32 <= v.size(); base += 32) {
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i)
            amax = std::max(amax, std::fabs(static_cast<float>(v[base + i])));
        if (amax == 0.0F) {
            for (int i = 0; i < 32; ++i) out[base + i] = 0.0;
            continue;
        }
        std::uint32_t bits = 0;
        const float s      = amax * (1.0F / 448.0F);
        std::memcpy(&bits, &s, 4);
        int e             = static_cast<int>(bits >> 23) + ((bits & 0x7fffffU) != 0 ? 1 : 0);
        e                 = std::max(1, std::min(253, e));
        const float scale = std::ldexp(1.0F, e - 127);
        const float inv   = std::ldexp(1.0F, 127 - e);
        for (int i = 0; i < 32; ++i) {
            out[base + i] = e4m3_rne(static_cast<float>(v[base + i]) * inv) * scale;
        }
    }
    return out;
}

// Sixteen values to E2M1 codes of an E4M3 scale, `part` of the largest: the coded values, and in
// `left` what they leave over.
std::array<double, 16> take_a4_term(std::array<float, 16>& left, float part) {
    std::array<double, 16> coded{};
    float amax = 0.0F;
    for (const float x : left) amax = std::max(amax, std::fabs(x));
    const auto scale = static_cast<float>(e4m3_rne(amax * part));
    if (scale == 0.0F) return coded;
    for (std::size_t i = 0; i < 16; ++i) {
        // E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6, to the nearest, a tie to the even code.
        const float a    = std::min(6.0F, std::fabs(left[i] * (1.0F / scale)));
        const float step = a < 2.0F ? 0.5F : a < 4.0F ? 1.0F : 2.0F;
        const float q    = std::copysign(std::nearbyint(a / step) * step, left[i]);
        coded[i]         = static_cast<double>(q) * scale;
        left[i]          = std::fma(-q, scale, left[i]);
    }
    return coded;
}

// The activation of the NVFP4 banks' FP4 MMA (launch_moe_a4x2_quantize): the row times a power of
// two that brings its largest value to [1024, 2048), then per 16 values two terms, the second of
// what the first left over, each with a scale of a sixth or a quarter of its largest value: the
// pair of scales with the least sum of squares left, the earlier one in a tie.
std::vector<double> quantized_a4x2(const std::vector<double>& v) {
    float most = 0.0F;
    for (const double x : v) most = std::max(most, std::fabs(static_cast<float>(x)));
    std::vector<double> out(v.size(), 0.0);
    if (most == 0.0F) return out;
    int e = 0;
    std::frexp(most, &e); // most = m * 2^e, m in [0.5, 1)
    const float factor = std::ldexp(1.0F, std::min(126, 11 - e));
    constexpr std::array<float, 2> parts{1.0F / 6.0F, 1.0F / 4.0F};
    for (std::size_t base = 0; base + 16 <= v.size(); base += 16) {
        std::array<float, 16> values{};
        for (std::size_t i = 0; i < 16; ++i) values[i] = static_cast<float>(v[base + i]) * factor;
        float least = std::numeric_limits<float>::infinity();
        for (const float first_part : parts) {
            std::array<float, 16> left = values;
            const auto first           = take_a4_term(left, first_part);
            for (const float second_part : parts) {
                std::array<float, 16> rest = left;
                const auto second          = take_a4_term(rest, second_part);
                float error                = 0.0F;
                for (const float x : rest) error = std::fma(x, x, error);
                if (error >= least) continue;
                least = error;
                for (std::size_t i = 0; i < 16; ++i) {
                    out[base + i] = (first[i] + second[i]) / factor;
                }
            }
        }
    }
    return out;
}

std::vector<double> quantized_a8(const std::vector<double>& v, bool mx = false, bool fp4 = false) {
    if (fp4) return quantized_a4x2(v);
    if (mx) return quantized_mx8(v);
    std::vector<double> out(v.size());
    for (std::size_t base = 0; base + 32 <= v.size(); base += 32) {
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(static_cast<float>(v[base + i])));
        const float inv   = amax > 0.0F ? 127.0F / amax : 0.0F;
        const float scale = amax / 127.0F;
        for (int i = 0; i < 32; ++i) {
            const float q = std::min(127.0F, std::max(-127.0F, std::nearbyint(static_cast<float>(v[base + i]) * inv)));
            out[base + i] = static_cast<double>(q) * static_cast<double>(scale);
        }
    }
    return out;
}

// Which grouped stages of a T-token call compute A8 (an R8 stage of the plan moe selects).
struct A8Stages {
    bool gate_up = false, down = false;
    bool mx = false; // both quantize as MXFP8 (--part mx8 on MXFP4 banks)
    bool fp4 = false; // both as two NVFP4 rows (fp4_banks)
};

// Whether the build runs the case's W4A8 stages on its FP4 MMA (moe.cpp a4x2_plan).
bool fp4_banks(const Case& c) {
    return ops::detail::kNativeNvfp4 && c.gate_up == QType::NVFP4 && c.down == QType::NVFP4 &&
           !c.up && c.input_pad == 0 && c.hidden % 64 == 0 && c.inter % 64 == 0;
}

// Whether the grouped W4A8 of MXFP4 banks quantizes MXFP8 (the block-scaled MMA): by default on
// sm_120a builds except under --part int8; --part mx8 forces it.
bool g_mx8 = false;

// The stages a plan quantizes: its R8 stages, or both under the grouped W4A8 (MXFP8 where the
// block-scaled MMA takes MXFP4 banks), which the speed profile runs from 64 tokens.
A8Stages a8_stages(const Case& c, const ops::detail::moe::MoePlan& p) {
    if (p.w4a8()) {
        return {p.w4a8_gate_up, p.w4a8_down,
                g_mx8 && p.w4a8_gate_up && p.w4a8_down && c.gate_up == QType::MXFP4 &&
                    c.down == QType::MXFP4,
                fp4_banks(c)};
    }
    return {p.gate_up_r8 >= 0, p.down_r8 >= 0};
}

bool reference_token(const Case& c, const Layer& l, const std::vector<double>& x,
                     std::vector<double>& r, A8Stages a8 = {}) {
    const auto E = c.experts, H = c.hidden, F = c.inter;
    // The routed experts' gate/up input (the router and the shared expert read x as it is),
    // widened with zeros to a padded bank's K.
    std::vector<double> xw = x;
    xw.resize(static_cast<std::size_t>(H + c.input_pad), 0.0);
    const std::vector<double> xe = a8.gate_up ? quantized_a8(xw, a8.mx, a8.fp4) : xw;
    std::vector<double> logit(E), score(E), rank(E);
    for (int e = 0; e < E; ++e) {
        logit[e] = dot(l.router, e, x) + (l.has_router_bias ? l.router_bias.values[e] : 0.0);
    }
    const bool sigmoid = c.config.scoring == ops::MoeScoring::Sigmoid;
    const double m = *std::max_element(logit.begin(), logit.end());
    double z = 0.0;
    for (int e = 0; e < E; ++e) {
        score[e] = sigmoid ? 1.0 / (1.0 + std::exp(-logit[e])) : std::exp(logit[e] - m);
        z += score[e];
    }
    for (int e = 0; e < E; ++e) {
        if (!sigmoid) score[e] /= z;
        rank[e] = score[e] + (l.has_selection_bias ? l.selection_bias.values[e] : 0.0);
    }
    std::vector<int> order(E);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank[a] > rank[b]; });
    if (c.top_k < E) {
        const double gap = rank[order[c.top_k - 1]] - rank[order[c.top_k]];
        if (gap <= 1e-6 * std::max(1.0, std::abs(rank[order[c.top_k - 1]]))) return false;
    }
    double sum = 0.0;
    for (int k = 0; k < c.top_k; ++k) sum += score[order[k]];
    r.assign(static_cast<std::size_t>(H), 0.0);
    const bool interleaved = c.config.gate_up_layout == ops::MoeGateUpLayout::Interleaved;
    std::vector<std::vector<double>> expert(static_cast<std::size_t>(c.top_k));
    parallel_for(c.top_k, [&](int k) {
        const int e = order[k];
        std::vector<double> mid(F);
        for (int i = 0; i < F; ++i) {
            if (relu2(c)) {
                const int ur = e * F + i;
                const double u = dot(l.gate_up, ur, xe) + (l.has_expert_bias ? l.gate_up_bias.values[ur] : 0.0);
                mid[i] = round_bf16(act(c.config, u, 0.0));
                continue;
            }
            if (c.up) {
                const int row = e * F + i;
                mid[i] =
                    round_bf16(act_halves(c.config, dot(l.gate_up, row, xe), dot(l.up, row, xe)));
                continue;
            }
            const int gr = e * 2 * F + (interleaved ? 2 * i : i);
            const int ur = e * 2 * F + (interleaved ? 2 * i + 1 : F + i);
            const double g = dot(l.gate_up, gr, xe) + (l.has_expert_bias ? l.gate_up_bias.values[gr] : 0.0);
            const double u = dot(l.gate_up, ur, xe) + (l.has_expert_bias ? l.gate_up_bias.values[ur] : 0.0);
            mid[i] = round_bf16(act(c.config, g, u));
        }
        if (a8.down) mid = quantized_a8(mid, a8.mx, a8.fp4);
        expert[k].resize(static_cast<std::size_t>(H));
        for (int h = 0; h < H; ++h) {
            const int row = e * H + h;
            const double y = dot(l.down, row, mid) + (l.has_expert_bias ? l.down_bias.values[row] : 0.0);
            expert[k][h]   = round_bf16(y);
        }
    });
    for (int k = 0; k < c.top_k; ++k) {
        const int e = order[k];
        double w    = c.config.renormalize ? score[e] / sum : score[e];
        w *= c.config.routed_scale;
        if (l.has_expert_scale) w *= l.expert_scale.values[e];
        w = static_cast<double>(static_cast<float>(w));
        for (int h = 0; h < H; ++h) r[h] += w * expert[k][h];
    }
    if (l.has_shared) {
        const int Fs = c.shared_inter;
        std::vector<double> mid(Fs);
        for (int i = 0; i < Fs; ++i) {
            if (relu2(c)) { // the up projection stored in BF16, then relu^2
                const double u = round_bf16(dot(l.shared_gate_up, i, x));
                mid[i] = round_bf16(u > 0.0 ? u * u : 0.0);
                continue;
            }
            const double g = dot(l.shared_gate_up, i, x);
            const double u =
                c.shared_up_format ? dot(l.shared_up, i, x) : dot(l.shared_gate_up, Fs + i, x);
            mid[i] = round_bf16(g / (1.0 + std::exp(-g)) * u);
        }
        double gate = 1.0;
        if (l.has_shared_gate) gate = 1.0 / (1.0 + std::exp(-round_bf16(dot(l.shared_gate, 0, x))));
        for (int h = 0; h < H; ++h) r[h] += gate * round_bf16(dot(l.shared_down, h, mid));
    }
    return true;
}

// NINFERNO_TEST_MOE_CASE=<text> runs only the cases whose label holds the text (the checks
// without a case are skipped), so one case can loop alone. A filter that matches no case fails
// the run (main): a mistyped or stale one would otherwise pass having checked nothing. The filter
// applies to each process, so under ctest a filter right for one --part fails every part that
// holds no matching case; the message names the part. The old name, NINFERNO_MOE_TEST_CASE, is
// not read: a shell that still sets it runs every case, and gets a warning.
const std::string& case_filter() {
    static const std::string filter = [] {
        const char* v = std::getenv("NINFERNO_TEST_MOE_CASE");
        if (v == nullptr && std::getenv("NINFERNO_MOE_TEST_CASE") != nullptr) {
            std::cerr << "moe: NINFERNO_MOE_TEST_CASE is the old name and is ignored; set "
                         "NINFERNO_TEST_MOE_CASE to filter the cases\n";
        }
        return std::string(v != nullptr ? v : "");
    }();
    return filter;
}

bool filtering() { return !case_filter().empty(); }

int matched_cases = 0; // the case checks the filter let through

bool filtered_out(const std::string& label) {
    if (!filtering()) return false;
    if (label.find(case_filter()) == std::string::npos) return true;
    ++matched_cases;
    return false;
}

// Every completed filtered run says what the filter let through (main's exception path, the 77
// skips and the usage error print nothing); false when it let nothing. `part` is main's --part
// argument, empty for the whole suite.
bool filter_matched(const std::string& part) {
    if (!filtering()) return true;
    std::cout << "moe: NINFERNO_TEST_MOE_CASE=\"" << case_filter() << "\" ran " << matched_cases
              << " case check(s)\n";
    if (matched_cases != 0) return true;
    std::cerr << "moe: the case filter matched no case"
              << (part.empty() ? std::string()
                               : " in --part " + part +
                                     " (it applies to each process: a part without a matching "
                                     "case fails)")
              << '\n';
    return false;
}

// A live contiguous packet and the same two quartets in a padded row.
// Include finite overflow, both infinities and a negative zero.
int check_volta_packets() {
    constexpr std::array<std::uint16_t, 8> bf16{0,      0x8000, 0x3f80, 0xbf80,
                                                0x4780, 0xc780, 0x7f80, 0xff80};
    constexpr std::array<std::uint16_t, 8> fp16{0,      0x3c00, 0x8000, 0xbc00,
                                                0x7bff, 0x7c00, 0xfbff, 0xfc00};
    constexpr int k = 2048, rows = 17;
    std::vector<std::uint16_t> x(rows * k);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = bf16[i % 8];
    DeviceBuffer input(x.size() * 2);
    const auto stream = cudaStreamPerThread;
    check(cudaMemcpyAsync(input.p, x.data(), input.bytes, cudaMemcpyHostToDevice, stream),
          "Volta packets");
    for (int width : {k, k + 64}) {
        std::vector<std::uint16_t> y(rows * width);
        DeviceBuffer output(y.size() * 2);
        ops::detail::moe::launch_volta_x_f16(input.p, k, rows, k, width, output.p, stream);
        check(cudaMemcpyAsync(y.data(), output.p, output.bytes, cudaMemcpyDeviceToHost, stream),
              "Volta packed row");
        check(cudaStreamSynchronize(stream), "Volta packed row sync");
        for (std::size_t i = 0; i < y.size(); ++i) {
            if (y[i] != (i % width < k ? fp16[i % 8] : 0)) {
                std::cerr << "Volta FP16 packet order or clipping differs\n";
                return 1;
            }
        }
    }
    return 0;
}

// The gate mask leaves a single output row. Compare a partial last round
// and every token tile against both the original schedule and an independent
// FP64 dot. The dyadic products also sum exactly in FP32.
int check_shared_gate() {
    namespace g = ops::detail::generic;
    if (filtered_out("BF16 shared expert single-row gate")) return 0;
    DeviceContext context;
    std::vector<int> schedules;
    for (int i = 0; i < g::rmma_schedule_count(); ++i) {
        const auto s = g::rmma_schedule_info(i);
        if (s.warps_m != 1 || s.m_tiles != 1 || s.n_tiles != 1) continue;
        if ((s.warps_k == 16 && s.cluster == 1) ||
            (build_features().clusters && s.warps_k == 8 && s.cluster == 8))
            schedules.push_back(i);
    }
    if (schedules.size() != (build_features().clusters ? 2U : 1U))
        throw std::runtime_error("missing shared gate reference schedule");

    int cases = 0, compact = 0;
    std::mt19937 rng(79211u);
    // Include partial turns on each side of the diagonal gate's last K step.
    for (const int k :
         {992, 1024, 1056, 1536, 1984, 2048, 2080, 2304, 2816, 3072, 4064, 4096, 4128}) {
        for (const bool exact : {true, false}) {
            auto w      = make_matrix(QType::BF16, 1, k, rng());
            auto dyadic = [&] { return to_bf16((static_cast<int>(rng() % 33) - 16) / 32.0); };
            if (exact) {
                for (auto& v : w.bf16) v = dyadic();
            }
            std::vector<std::uint16_t> x(33 * k);
            for (auto& v : x)
                v = exact ? dyadic() : to_bf16((static_cast<int>(rng() % 2001) - 1000) / 1000.0);
            // Make a transposition or exchange of adjacent splits visible.
            // These exact dyadic lanes exercise both ends of each 32-value step.
            if (exact) {
                for (int t = 0; t < 33; ++t) {
                    for (int i = 0; i + 63 < k; i += 64) {
                        x[t * k + i]      = to_bf16((t + 1) / 64.0);
                        x[t * k + i + 63] = to_bf16(-(t + 1) / 128.0);
                    }
                }
            }
            std::array<std::uint16_t, 33> oracle{};
            if (exact) {
                for (int j = 0; j < 33; ++j) {
                    double dot = 0;
                    for (int i = 0; i < k; ++i) dot += w.at(0, i) * from_bf16(x[j * k + i]);
                    oracle[j] = to_bf16(dot);
                }
            }
            DeviceBuffer dx(x.size() * 2), dy(128 * 2);
            // The matrix fixture uses the default stream for its initial copy.
            check(cudaDeviceSynchronize(), "gate fixture ready");
            if (exact) {
                check(cudaMemcpyAsync(w.device.p, w.bf16.data(), w.device.bytes,
                                      cudaMemcpyHostToDevice, context.stream),
                      "gate weights");
            }
            check(cudaMemcpyAsync(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice, context.stream),
                  "gate input");
            for (int t = 1; t <= 33; ++t) {
                Tensor input(dx.p, DType::BF16, {k, t});
                Tensor output(static_cast<std::uint16_t*>(dy.p) + 32, DType::BF16, {1, t});
                auto result = [&](auto launch) {
                    check(cudaMemsetAsync(dy.p, 0xa5, dy.bytes, context.stream), "gate poison");
                    launch();
                    std::array<std::uint16_t, 128> y{};
                    check(cudaMemcpyAsync(y.data(), dy.p, dy.bytes, cudaMemcpyDeviceToHost,
                                          context.stream),
                          "gate");
                    context.synchronize();
                    for (int j = 0; j < 128; ++j) {
                        if (j < 32 || j >= 32 + t) {
                            if (y[j] != 0xa5a5) throw std::runtime_error("gate output guard");
                        } else if (exact && y[j] != oracle[j - 32]) {
                            throw std::runtime_error("gate FP64 mismatch");
                        }
                    }
                    return y;
                };
                const auto before = result([&] {
                    g::linear(input, w.weight, output, ops::LinearPolicy::A16Only, nullptr,
                              context.stream);
                });
                if (before != result([&] {
                        ops::detail::moe::shared_gate(input, w.weight, output, nullptr,
                                                      context.stream);
                    }))
                    throw std::runtime_error("shared gate changed selected route's output");

                ++cases;
                if (!build_features().mma_tensor || k < 1024 || k > 4096 || t > 32) continue;
                auto a   = g::weight_args(w.weight);
                a.x      = input.data;
                a.ldx    = k;
                a.tokens = t;
                a.rows   = 1;
                a.out[0] = output.data;
                a.ld[0] = a.segment_end[0] = 1;
                if (k == 2048 && build_features().mma_bf16_native) {
                    const auto single = result([&] {
                        if (!g::try_single_row_staged(a, context.stream))
                            throw std::runtime_error("shared gate staged path not exercised");
                    });
                    for (int i = 0; i < g::staged_schedule_count(); ++i) {
                        const auto tile = g::staged_schedule_info(i);
                        if (tile.rows != 64 || tile.tokens != 64 || !g::staged_fits(i)) continue;
                        const auto full = result(
                            [&] { g::launch_staged(i, g::Epilogue::Store, a, context.stream); });
                        if (single != full)
                            throw std::runtime_error("shared gate staged order mismatch");
                    }
                    auto misaligned = a;
                    misaligned.ldx++;
                    if (g::try_single_row_staged(misaligned, context.stream))
                        throw std::runtime_error("shared gate accepted unaligned rows");
                }

                for (int schedule : schedules) {
                    const auto stock = result([&] {
                        g::launch_rmma_bf16(schedule, g::Epilogue::Store, a, context.stream);
                    });
                    const auto small = result([&] {
                        if (!ops::detail::moe::try_single_row_bf16(schedule, a, context.stream))
                            throw std::runtime_error("shared gate not exercised");
                    });
                    if (small != stock) throw std::runtime_error("shared gate order mismatch");
                    ++compact;
                }
            }
        }
    }
    std::cout << "BF16 shared expert single-row gate " << cases << " selected, " << compact
              << " compact OK\n";
    return 0;
}

struct Run {
    std::vector<std::uint16_t> out;
    std::size_t peak = 0, capacity = 0;
};

Run run_op(const Case& c, const Layer& l, const std::vector<std::uint16_t>& x, std::int32_t offset,
           std::int32_t t, const std::vector<std::uint16_t>& residual,
           const ops::detail::moe::MoePlan* plan = nullptr, std::size_t forced_bytes = 0) {
    DeviceBuffer dx(static_cast<std::size_t>(t) * c.hidden * 2);
    dx.copy_from_host(x.data() + static_cast<std::size_t>(offset) * c.hidden, dx.bytes);
    DeviceBuffer dout(dx.bytes);
    if (c.epilogue == ops::MoeEpilogue::AddResidual) {
        dout.copy_from_host(residual.data() + static_cast<std::size_t>(offset) * c.hidden,
                            dout.bytes);
    } else {
        check(cudaMemset(dout.p, 0xff, dout.bytes), "poison");
    }
    Run run;
    run.capacity =
        forced_bytes != 0 ? forced_bytes : ops::moe_workspace_bytes(l.weights, c.config, t, t);
    DeviceArena workspace(std::max<std::size_t>(run.capacity, 256));
    Tensor tx(dx.p, DType::BF16, {c.hidden, t});
    Tensor tout(dout.p, DType::BF16, {c.hidden, t});
    if (plan != nullptr) {
        ops::detail::moe::moe_with_plan(tx, l.weights, c.config, c.epilogue, tout, workspace,
                                        nullptr, *plan);
    } else {
        ops::moe(tx, l.weights, c.config, c.epilogue, tout, workspace, nullptr);
    }
    check(cudaDeviceSynchronize(), "moe");
    run.peak = workspace.peak_used();
    run.out.resize(static_cast<std::size_t>(t) * c.hidden);
    check(cudaMemcpy(run.out.data(), dout.p, dout.bytes, cudaMemcpyDeviceToHost), "download");
    return run;
}

std::vector<std::uint16_t> random_bf16(std::size_t n, std::uint32_t seed, double lo, double hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(lo, hi);
    std::vector<std::uint16_t> out(n);
    for (auto& v : out) v = to_bf16(u(rng));
    return out;
}

// One call's output (tokens [offset, offset + t) of x) against the oracle, `a8` naming the stages
// that computed A8; returns the failure count.
int compare_run(const Case& c, const Layer& l, const std::vector<std::uint16_t>& x,
                const std::vector<std::uint16_t>& residual, std::int32_t offset, std::int32_t t,
                const Run& run, A8Stages a8, const std::string& label) {
    int failures = 0;
    if (run.peak > run.capacity) {
        std::cerr << label << ": workspace " << run.peak << " above capacity " << run.capacity << '\n';
        ++failures;
    }
    double err2 = 0.0, ref2 = 0.0, worst = 0.0, scale = 0.0;
    int compared = 0, ties = 0;
    // Sample: every token of a small call, 12 spread over a large one.
    std::vector<std::int32_t> sample;
    for (std::int32_t token = 0; token < t; ++token) {
        if (t <= 24 || token % (t / 12) == 0) sample.push_back(token);
    }
    std::vector<std::vector<double>> reference(sample.size()); // empty: a near-tie selection
    parallel_for(static_cast<int>(sample.size()), [&](int i) {
        const std::size_t base = static_cast<std::size_t>(offset + sample[i]) * c.hidden;
        std::vector<double> xs(c.hidden), r;
        for (int h = 0; h < c.hidden; ++h) xs[h] = from_bf16(x[base + h]);
        if (reference_token(c, l, xs, r, a8)) reference[i] = std::move(r);
    });
    for (std::size_t i = 0; i < sample.size(); ++i) {
        const std::int32_t token     = sample[i];
        const std::vector<double>& r = reference[i];
        if (r.empty()) {
            ++ties;
            continue;
        }
        ++compared;
        const std::size_t base = static_cast<std::size_t>(offset + token) * c.hidden;
        for (int h = 0; h < c.hidden; ++h) {
            double ref = r[h];
            if (c.epilogue == ops::MoeEpilogue::AddResidual) ref += from_bf16(residual[base + h]);
            const double got = from_bf16(run.out[static_cast<std::size_t>(token) * c.hidden + h]);
            if (!std::isfinite(got)) {
                worst = INFINITY;
                continue;
            }
            err2 += (got - ref) * (got - ref);
            ref2 += ref * ref;
            worst = std::max(worst, std::abs(got - ref));
            scale = std::max(scale, std::abs(ref));
        }
    }
    const double rel = ref2 > 0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    // BF16 storage of the product and of each expert output, and FP32 accumulation: the
    // relative L2 criterion is a few BF16 ulps. An A8 stage answers to the same criterion against
    // the oracle of its quantized activation (the quantization error is not the kernel's).
    const bool ok = compared > 0 && std::isfinite(worst) && rel <= 1.5e-2 && worst <= 0.08 * scale + 1e-3;
    if (!ok) {
        std::cerr << label << ": rel_l2 " << rel << " worst " << worst << " (max |ref| " << scale
                  << ") compared " << compared << " near-ties " << ties << '\n';
        ++failures;
    } else {
        std::cout << label << ": rel_l2 " << rel << " compared " << compared << " near-ties " << ties << '\n';
    }
    return failures;
}

// A 16-slot job uses the original two-subtile kernels with the same K splits. Compare the
// complete layer byte-for-byte, as well as against the CPU reference. Selecting both experts
// gives each of them every column, including the last odd half-warp and the next job.
int check_q20_short(int hidden, int inter, bool interleaved) {
    Case c{};
    c.label = inter == 128
                  ? "Q2_0 two waves H" + std::to_string(hidden)
                  : "Q2_0 short Down F" + std::to_string(inter) + " H" + std::to_string(hidden);
    if (filtered_out(c.label)) return 0;
    c.experts = c.top_k = c.config.top_k = 2;
    c.hidden                             = hidden;
    c.inter                              = inter;
    c.gate_up = c.down  = QType::GGML_Q2_0;
    c.config.activation = interleaved ? ops::MoeActivation::GeGluTanh : ops::MoeActivation::SwiGlu;
    c.config.gate_up_layout =
        interleaved ? ops::MoeGateUpLayout::Interleaved : ops::MoeGateUpLayout::Concatenated;
    c.expert_bias       = interleaved;
    c.epilogue          = ops::MoeEpilogue::Store;
    const auto seed     = 600U + static_cast<std::uint32_t>(hidden);
    const Layer l       = make_layer(c, seed);
    const auto x        = random_bf16(17U * c.hidden, seed + 21, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    ops::detail::moe::MoePlan plan{};
    plan.gate_up_schedule = ops::detail::moe::streaming_schedule(c.hidden);
    plan.down_schedule    = ops::detail::moe::down_streaming_schedule(c.inter / 128);
    auto control          = plan;
    control.job_columns   = 16;
    int failures          = 0;
    for (const int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17}) {
        const Run run    = run_op(c, l, x, 0, t, residual, &plan);
        const Run ref    = run_op(c, l, x, 0, t, residual, &control);
        const auto label = c.label + " T=" + std::to_string(t);
        failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, plan), label);
        if (ref.out != run.out) {
            std::cerr << label << ": bytes differ from two-subtile jobs\n";
            ++failures;
        }
    }
    return failures;
}

int check_case(const Case& c, std::uint32_t seed, const std::vector<std::int32_t>& widths) {
    if (filtered_out(c.label)) return 0;
    const Layer l = make_layer(c, seed);
    const std::int32_t t_max = *std::max_element(widths.begin(), widths.end());
    const auto x        = random_bf16(static_cast<std::size_t>(t_max) * c.hidden, seed + 21, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    int failures = 0;
    for (const std::int32_t t : widths) {
        const Run run = run_op(c, l, x, 0, t, residual);
        const auto plan = ops::detail::moe::select_plan(l.weights, c.config, t, ops::prefill_routes_active());
        const A8Stages a8       = a8_stages(c, plan);
        const std::string label = c.label + " T=" + std::to_string(t) +
                                  (a8.gate_up || a8.down ? " (" + ops::detail::moe::plan_name(plan) + ")" : "");
        failures += compare_run(c, l, x, residual, 0, t, run, a8, label);
    }
    return failures;
}

// The down tile sums K in one order. Give a job two sub-tiles to
// force the original decoder with the same weights and arithmetic.
int check_single_subtile_down(const Case& c, std::uint32_t seed) {
    if (filtered_out(c.label)) return 0;
    namespace moe   = ops::detail::moe;
    const auto plan = moe::parse_plan("rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16", c.hidden).value();
    auto control    = plan;
    control.job_columns *= 2;
    const Layer l       = make_layer(c, seed);
    const auto x        = random_bf16(32U * c.hidden, seed + 21, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    int failures        = 0;
    for (const int t : {1, 3, 4, 8, 17, 32}) {
        const Run run    = run_op(c, l, x, 0, t, residual, &plan);
        const Run ref    = run_op(c, l, x, 0, t, residual, &control);
        const auto label = c.label + " T=" + std::to_string(t);
        failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, plan), label);
        if (ref.out != run.out) {
            std::cerr << label << ": bytes differ from the original down decoder\n";
            ++failures;
        }
    }
    return failures;
}

// Under the prefill profile every call gives a token the same bytes, the narrow ones a prompt's
// last tokens may leave included; where the shared expert runs those on a kernel of their own,
// every longer one.
int check_invariance(const Case& c, std::uint32_t seed) {
    if (filtered_out(c.label)) return 0;
    const Layer l = make_layer(c, seed);
    std::int32_t apart =
        l.has_shared ? test::narrow_prefill_tokens(l.weights.shared_down, c.shared_policy) : 0;
    if (l.has_shared && !device_class().features.mma_tensor) { // Volta: by the format of each
        apart =
            std::max(apart, test::narrow_prefill_tokens(l.weights.shared_gate_up, c.shared_policy));
    }
    const std::int32_t wide = 300;
    const auto x        = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 31, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
    const ops::ScopedPrefillRoutes profile(true);
    ops::detail::moe::set_staged_router(false); // the register MMA's router: the same bytes
    const Run reference = run_op(c, l, x, 0, wide, residual);
    ops::detail::moe::set_staged_router(true);
    int failures = 0;
    const std::pair<std::int32_t, std::int32_t> windows[] = {
        {0, 1},  {0, 2},  {0, 4},  {0, 8},  {0, 9},     {5, 3},    {31, 7},  {40, 16},  {299, 1},
        {0, 17}, {0, 64}, {0, 65}, {5, 17}, {100, 200}, {283, 17}, {1, 299}, {17, 130}, {60, 36}};
    int compared = 0;
    for (const auto [offset, t] : windows) {
        if (t <= apart) continue;
        const Run run = run_op(c, l, x, offset, t, residual);
        ++compared;
        if (std::memcmp(run.out.data(), reference.out.data() + static_cast<std::size_t>(offset) * c.hidden,
                        run.out.size() * 2) != 0) {
            std::cerr << c.label << " invariance: window " << offset << "+" << t << " differs\n";
            ++failures;
        }
    }
    if (failures == 0) {
        std::cout << c.label << ": " << compared << " windows byte-identical to the wide call\n";
    }
    return failures;
}

// Under the invariant profile (--activations exact) every call, a single token included, gives a
// token the same bytes as the wide call.
int check_invariant_profile(const Case& c, std::uint32_t seed) {
    if (filtered_out(c.label)) return 0;
    const Layer l = make_layer(c, seed);
    const std::int32_t wide = 300;
    const auto x        = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 31, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
    int failures = 0;
    for (const bool prefill : {false, true}) {
        const ops::ScopedPrefillRoutes profile(prefill);
        const ops::ScopedInvariantRoutes invariant(true);
        ops::detail::moe::set_staged_router(false); // the register MMA's router: the same bytes
        const Run reference = run_op(c, l, x, 0, wide, residual);
        ops::detail::moe::set_staged_router(true);
        const std::pair<std::int32_t, std::int32_t> windows[] = {
            {0, 1},   {7, 1},  {299, 1}, {0, 2},    {3, 4},   {0, 8},   {1, 9},
            {5, 16},  {0, 17}, {40, 33}, {100, 200}, {283, 17}, {1, 299}};
        for (const auto [offset, t] : windows) {
            const Run run = run_op(c, l, x, offset, t, residual);
            if (std::memcmp(run.out.data(),
                            reference.out.data() + static_cast<std::size_t>(offset) * c.hidden,
                            run.out.size() * 2) != 0) {
                std::cerr << c.label << " invariant profile" << (prefill ? " (prefill)" : "")
                          << ": window " << offset << "+" << t << " differs\n";
                ++failures;
            }
        }
    }
    if (failures == 0) {
        std::cout << c.label << ": invariant profile, 13 windows x 2 byte-identical to the wide call\n";
    }
    return failures;
}

// Every token visits all experts. A single job per expert at T=5..8
// exercises both halves of a paired reduction, including partial tails.
// A one-column plan uses the singleton path, even on a wide input.
int check_gate_pair(const Case& c, std::uint32_t seed, bool frag) {
    if (filtered_out(c.label)) return 0;
    namespace moe       = ops::detail::moe;
    const auto plan     = moe::parse_plan("r8.w4r1|r8.w4r1", c.hidden).value();
    auto control        = plan;
    control.job_columns = 1;
    Layer l             = make_layer(c, seed);
    if (frag) {
        auto& m                     = l.gate_up;
        auto bytes                  = m.packed.payload;
        const std::size_t row_bytes = m.packed.code_plane_bytes / m.n;
        for (int r = 0; r < m.n; ++r) {
            const std::size_t at = r * row_bytes;
            ggml_frag_row(m.qtype, m.k, m.packed.payload.data() + at, bytes.data() + at, true);
        }
        m.device.copy_from_host(bytes.data(), bytes.size());
        l.weights.gate_up.layout = QuantLayout::GgmlFrag;
    }
    const auto x        = random_bf16(17U * c.hidden, seed + 21, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    int failures        = 0;
    for (const int t : {1, 2, 3, 4, 5, 6, 7, 8, 17}) {
        const Run run = run_op(c, l, x, 0, t, residual, &plan);
        // A one-column control can have more jobs than the narrowest
        // production plan. Keep the public bound for the tested plan.
        const auto bytes = moe::plan_workspace_bytes(l.weights, c.config, t, control);
        const Run ref    = run_op(c, l, x, 0, t, residual, &control, bytes);
        const auto label = c.label + " T=" + std::to_string(t);
        failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, plan), label);
        if (ref.out != run.out) {
            std::cerr << label << ": bytes differ from one-column jobs\n";
            ++failures;
        }
    }
    return failures;
}

// The grouped R8 route under an A8 expert policy: every R8 schedule on both stages and on each
// stage alone against the oracle of the quantized activations; a slot's bytes depend on its own
// activation only, so every call with R8 on both stages gives a token the bytes of the widest one
// of the same router whatever its schedule, T or position (the SIMT router's calls to kDecodeWidth,
// the register MMA's from there to 63 tokens). The default route takes R8 (w4r1) on gate/up by
// expect_gate_up_r8, on Volta's build on the down stage too; its bytes, too, do not depend on T or
// position (the heuristic route: a measured table's bands may change the down stage between
// widths). Two exceptions keep A16: a call past kR8Tokens (refused for a forced R8 plan), and a
// bank whose K is too wide for a CTA's shared memory (check_r8_k_limit). Any R8 plan under A16Only
// is refused, and the default route there stays on the register MMA.
int check_r8(const Case& base, std::uint32_t seed, const std::vector<std::int32_t>& widths) {
    if (filtered_out(base.label)) return 0;
    namespace moe = ops::detail::moe;
    Case c         = base;
    c.expert_policy = ops::LinearPolicy::AllowA8;
    const Layer l  = make_layer(c, seed);
    constexpr std::int32_t both = kDecodeWidth, widest = kWideR8, past_r8 = moe::kR8Tokens + 1;
    // A shared expert's projections take the generic path's route at each width (a Q8 one's the
    // ring tile from five tokens), so the calls of such a layer are held to the oracle.
    const bool shared = c.shared_inter > 0;
    const auto x = random_bf16(static_cast<std::size_t>(past_r8) * c.hidden, seed + 21, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    int failures        = 0;
    // The default plan at T with the given R8 stages.
    const auto forced = [&](std::int32_t t, int gate_up_r8, int down_r8) {
        // One router schedule at every width: Volta's HMMA plan from 17 tokens on has its own, and
        // another order of the logits' sums.
        auto p        = moe::select_plan(l.weights, c.config, std::min(t, kDecodeWidth), false);
        p.gate_up_r8  = gate_up_r8;
        p.down_r8     = down_r8;
        p.volta_hmma  = false; // the forced stages, not Volta's HMMA plan
        p.job_columns = moe::plan_job_columns(p);
        return p;
    };
    const auto reference_plan = forced(both, 0, 0);
    const Run reference       = run_op(c, l, x, 0, both, residual, &reference_plan);
    failures += compare_run(c, l, x, residual, 0, both, reference, {true, true},
                            c.label + " A8 T=" + std::to_string(both) + " (" +
                                moe::plan_name(reference_plan) + ")");
    const auto same_bytes = [&](const Run& run, const Run& wide_run, std::int32_t width,
                                std::int32_t offset, const std::string& label) {
        if (std::memcmp(run.out.data(),
                        wide_run.out.data() + static_cast<std::size_t>(offset) * c.hidden,
                        run.out.size() * 2) != 0) {
            std::cerr << label << ": bytes differ from the T=" << width << " call ("
                      << moe::plan_name(moe::select_plan(l.weights, c.config, width, false))
                      << " by default)\n";
            ++failures;
        }
    };
    // Even one-slot jobs can belong to distinct tokens. A forced
    // width-one plan must not specialize them as single-token decode.
    if (!shared) {
        auto single_job        = forced(2, 0, 0);
        single_job.job_columns = 1;
        const Run run          = run_op(c, l, x, 0, 2, residual, &single_job);
        same_bytes(run, reference, both, 0, c.label + " R8 width-one jobs");
    }
    for (const std::int32_t t : widths) {
        if (t > both) {
            std::cerr << c.label << ": width " << t << " past the SIMT router's " << both << '\n';
            ++failures;
            continue;
        }
        const std::int32_t offset = both - t;
        for (int s = 0; s < moe::r8_schedule_count(); ++s) {
            for (const auto& [gu, dn] : {std::pair{s, s}, std::pair{s, -1}, std::pair{-1, s}}) {
                const auto p            = forced(t, gu, dn);
                const Run run           = run_op(c, l, x, offset, t, residual, &p);
                const std::string label = c.label + " A8 T=" + std::to_string(t) + "+" +
                                          std::to_string(offset) + " (" + moe::plan_name(p) + ")";
                if (dn >= 0) {
                    // The R8 down stage's fused combine against the separate combine kernel.
                    moe::set_fused_combine(false);
                    const Run separate = run_op(c, l, x, offset, t, residual, &p);
                    moe::set_fused_combine(true);
                    if (std::memcmp(run.out.data(), separate.out.data(), run.out.size() * 2) != 0) {
                        std::cerr << label << ": the fused combine's bytes differ from combine's"
                                  << std::endl;
                        ++failures;
                    }
                }
                if (gu >= 0 && dn >= 0 && !shared) {
                    same_bytes(run, reference, both, offset, label);
                    if (t != widths.front()) continue; // the oracle once per schedule
                }
                failures += compare_run(c, l, x, residual, offset, t, run, a8_stages(c, p), label);
            }
        }
    }
    // The wide calls: jobs of up to kR8JobColumns slots, an expert of more in several.
    {
        const auto wide_plan = forced(widest, 0, 0);
        const Run wide       = run_op(c, l, x, 0, widest, residual, &wide_plan);
        failures += compare_run(c, l, x, residual, 0, widest, wide, {true, true},
                                c.label + " A8 T=" + std::to_string(widest) + " (" +
                                    moe::plan_name(wide_plan) + ")");
        for (const std::int32_t t : {both + 1, 24}) {
            const auto p  = forced(t, 0, 0);
            const Run run = run_op(c, l, x, widest - t, t, residual, &p);
            const std::string label =
                c.label + " A8 T=" + std::to_string(t) + " (" + moe::plan_name(p) + ")";
            if (shared) {
                failures +=
                    compare_run(c, l, x, residual, widest - t, t, run, a8_stages(c, p), label);
            } else {
                same_bytes(run, wide, widest, widest - t, label);
            }
        }
    }
    // One token past the widest R8 call is refused, on each stage.
    for (const bool gate_up_stage : {true, false}) {
        const auto past = forced(past_r8, gate_up_stage ? 0 : -1, gate_up_stage ? -1 : 0);
        bool refused    = false;
        try {
            (void)run_op(c, l, x, 0, past_r8, residual, &past);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) {
            std::cerr << c.label << ": an R8 " << (gate_up_stage ? "gate/up" : "down")
                      << " ran a call of " << past_r8 << " tokens\n";
            ++failures;
        }
    }
    // The default route at every T up to the SIMT router's widest, each token's bytes those of the
    // widest call at any T and position; past it the rule's.
    {
        // The heuristic route, not a measured table's plans: the class's shipped table may
        // carry this shape (ad106's does); it comes back afterwards.
        const auto shipped = ops::route_table_status();
        ops::clear_route_table();
        const Run wide_run = run_op(c, l, x, 0, both, residual);
        for (std::int32_t t = 1; t <= both; ++t) {
            const auto p = moe::select_plan(l.weights, c.config, t, false);
            const std::string label = c.label + " A8 default T=" + std::to_string(t) + " (" +
                                      moe::plan_name(p) + ")";
            if (p.gate_up_r8 != 0 || p.down_r8 != (expect_down_r8(l.weights, t) ? 0 : -1)) {
                std::cerr << label << ": not the R8 route\n";
                ++failures;
            }
            for (std::int32_t offset = 0; offset + t <= both; offset += std::max(1, both - t)) {
                const Run run = run_op(c, l, x, offset, t, residual);
                if (!shared) {
                    same_bytes(run, wide_run, both, offset, label + " +" + std::to_string(offset));
                }
                if (shared || (t == 1 && offset == 0)) {
                    failures +=
                        compare_run(c, l, x, residual, offset, t, run, a8_stages(c, p), label);
                }
            }
        }
        for (std::int32_t t = both + 1; t <= past_r8; ++t) {
            const auto p  = moe::select_plan(l.weights, c.config, t, false);
            const bool r8 = t < past_r8 && !p.volta_hmma && !p.w4a8() &&
                            expect_gate_up_r8(c.gate_up, c.experts, c.config.top_k, t);
            if ((p.gate_up_r8 == 0) != r8 ||
                p.down_r8 != (r8 && expect_down_r8(l.weights, t) ? 0 : -1)) {
                std::cerr << c.label << ": T=" << t << " took " << moe::plan_name(p) << '\n';
                ++failures;
            }
        }
        if (shipped.loaded) { (void)ops::load_route_table(shipped.path); }
    }
    // A16Only: the default route computes A16, and a forced R8 stage is refused.
    {
        Layer a16 = make_layer(base, seed);
        const auto p = moe::select_plan(a16.weights, base.config, 1, false);
        if (p.gate_up_r8 >= 0 || p.down_r8 >= 0) {
            std::cerr << base.label << ": A16Only took " << moe::plan_name(p) << '\n';
            ++failures;
        }
        bool refused = false;
        try {
            (void)run_op(base, a16, x, 0, 1, residual, &reference_plan);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) {
            std::cerr << base.label << ": A16Only ran an R8 stage\n";
            ++failures;
        }
    }
    // An activation off 16-byte alignment is refused before a launch, A8 or not: the router's
    // register MMA reads it in 16-byte words as the gate/up stages do, so no plan could take it.
    for (const bool a8 : {true, false}) {
        const Layer layer = a8 ? make_layer(c, seed) : make_layer(base, seed);
        DeviceBuffer dx((static_cast<std::size_t>(c.hidden) + 8) * 2), dout(c.hidden * 2);
        Tensor tx(static_cast<std::uint8_t*>(dx.p) + 2, DType::BF16, {c.hidden, 1});
        Tensor tout(dout.p, DType::BF16, {c.hidden, 1});
        DeviceArena workspace(
            std::max<std::size_t>(ops::moe_workspace_bytes(layer.weights, c.config, 1, 1), 256));
        bool refused = false;
        try {
            ops::moe(tx, layer.weights, c.config, c.epilogue, tout, workspace, nullptr);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused || cudaDeviceSynchronize() != cudaSuccess) {
            std::cerr << c.label << (a8 ? " A8" : " A16") << ": an unaligned activation was not "
                      << "refused before a launch\n";
            ++failures;
        }
    }
    if (failures == 0) std::cout << c.label << ": A8 R8 route, every schedule and width consistent\n";
    return failures;
}

const char* qname(QType q);

// The grouped W4A8 (MoePlan::w4a8): the prefill plan with both expert stages on the int8 tier,
// against the oracle with both stages' activations quantized per 32 values, and each token's bytes
// those of the widest call at any T and position and on every tile the layer admits (no K split; a
// slot's sums do not depend on its job). The widths cross a job (64 slots) and leave partial tiles.
int check_w4a8(const Case& base, std::uint32_t seed, const std::vector<std::int32_t>& widths) {
    if (filtered_out(base.label)) return 0;
    namespace moe           = ops::detail::moe;
    Case c                  = base;
    c.expert_policy         = ops::LinearPolicy::AllowA8;
    const Layer l           = make_layer(c, seed);
    const A8Stages a8{true, true, g_mx8 && c.gate_up == QType::MXFP4 && c.down == QType::MXFP4,
                      fp4_banks(c)};
    const std::int32_t wide = widths.back();
    const auto x = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 31, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
    // The prefill profile, as the other invariance checks: the shared expert's projections
    // (the generic path) are token-invariant only under it.
    const ops::ScopedPrefillRoutes profile(true);
    int failures      = 0;
    const auto forced = [&](std::int32_t t, int columns) {
        auto p = moe::select_plan(l.weights, c.config, t, true);
        p.w4a8_gate_up = p.w4a8_down = true;
        p.volta_hmma   = false; // the forced stages, not Volta's HMMA plan
        p.job_columns                = columns;
        return p;
    };
    const auto wide_plan = forced(wide, moe::kJobColumns);
    const Run wide_run   = run_op(c, l, x, 0, wide, residual, &wide_plan);
    failures += compare_run(c, l, x, residual, 0, wide, wide_run, a8,
                            c.label + " W4A8 T=" + std::to_string(wide));
    for (const int columns : {16, 32, moe::kJobColumns}) {
        if (!moe::w4a8_tile_admitted(l.weights, columns)) continue;
        for (const std::int32_t t : widths) {
            if (t == wide && columns == moe::kJobColumns) continue;
            const std::int32_t offset = wide - t;
            const auto p              = forced(t, columns);
            const Run run             = run_op(c, l, x, offset, t, residual, &p);
            const std::string label   = c.label + " W4A8 T=" + std::to_string(t) + "+" +
                                      std::to_string(offset) + " on tiles of " +
                                      std::to_string(columns);
            failures += compare_run(c, l, x, residual, offset, t, run, a8, label);
            if (std::memcmp(run.out.data(),
                            wide_run.out.data() + static_cast<std::size_t>(offset) * c.hidden,
                            run.out.size() * 2) != 0) {
                std::cerr << label << ": bytes differ from the T=" << wide << " call\n";
                ++failures;
            }
        }
    }
    // Each stage alone on the tier (#311: a layer whose other bank the tier does not read), the
    // other on the plan's register MMA: the oracle with that stage's activations alone quantized.
    // The block-scaled MMA takes two MXFP4 stages together only.
    if (!a8.mx) {
        for (const bool gate_up : {true, false}) {
            auto p         = moe::select_plan(l.weights, c.config, wide, true);
            p.gate_up_r8   = p.down_r8 = -1;
            p.w4a8_gate_up = gate_up;
            p.w4a8_down    = !gate_up;
            p.fp16_gate_up = p.fp16_down = false;
            p.volta_hmma   = false;
            const Run run  = run_op(c, l, x, 0, wide, residual, &p);
            failures +=
                compare_run(c, l, x, residual, 0, wide, run, {gate_up, !gate_up, false, a8.fp4},
                            c.label + " " + moe::plan_name(p) + " T=" + std::to_string(wide));
        }
    }
    // An A16 expert policy refuses the plan.
    {
        Case a16          = c;
        a16.expert_policy = ops::LinearPolicy::A16Only;
        const Layer la    = make_layer(a16, seed);
        auto p            = moe::select_plan(la.weights, a16.config, widths.front(), true);
        p.w4a8_gate_up    = p.w4a8_down = true;
        p.volta_hmma      = false;
        p.job_columns                   = moe::kJobColumns;
        bool refused      = false;
        try {
            (void)run_op(a16, la, x, 0, widths.front(), residual, &p);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) {
            std::cerr << c.label << ": a W4A8 plan ran under an A16 expert policy\n";
            ++failures;
        }
    }
    return failures;
}

// Each group has one exact peak in alternating halves. Quantization
// at unit scale must preserve each signed byte and the integer sum.
int check_s8_groups() {
    namespace moe   = ops::detail::moe;
    constexpr int k = 2048, rows = 3072, groups = rows * (k / 32);
    std::vector<std::uint16_t> x(rows * k);
    std::vector<std::int8_t> expected(x.size()), codes(x.size());
    std::vector<float> totals(groups), scales(groups), sums(groups);
    for (int g = 0; g < groups; ++g) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            int v = (j * 19 + g) % 243 - 121;
            if (j == g % 32) v = (g & 32) ? 127 : -127;
            x[g * 32 + j]        = to_bf16(v);
            expected[g * 32 + j] = static_cast<std::int8_t>(v);
            sum += v;
        }
        totals[g] = static_cast<float>(sum);
    }
    DeviceBuffer input(2 * x.size()), output(codes.size()), factors(groups * sizeof(float)),
        values(groups * sizeof(float));
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "s8 stream");
    check(cudaMemcpyAsync(input.p, x.data(), input.bytes, cudaMemcpyHostToDevice, stream),
          "s8 rows");
    const moe::MoeW4a8Buffers out{static_cast<std::int8_t*>(output.p),
                                  static_cast<float*>(factors.p), static_cast<float*>(values.p), k};
    moe::launch_moe_w4a8_quantize(input.p, k, k, rows, out, stream);
    check(cudaMemcpyAsync(codes.data(), output.p, output.bytes, cudaMemcpyDeviceToHost, stream),
          "s8 codes");
    check(cudaMemcpyAsync(scales.data(), factors.p, factors.bytes, cudaMemcpyDeviceToHost, stream),
          "s8 scales");
    check(cudaMemcpyAsync(sums.data(), values.p, values.bytes, cudaMemcpyDeviceToHost, stream),
          "s8 sums");
    check(cudaStreamSynchronize(stream), "s8 sync");
    check(cudaStreamDestroy(stream), "s8 destroy");
    if (codes != expected || sums != totals ||
        !std::all_of(scales.begin(), scales.end(), [](float s) { return s == 1.0F; })) {
        std::cerr << "W4A8 expert codes, scales or sums differ at unit scale\n";
        return 1;
    }
    return 0;
}

// The speed profile (a verify of many rows) takes the grouped W4A8 once the layer's experts have
// more than narrow_mean_slots slots on average, on admitted banks and by default; a call that
// gives them no more, 64 tokens or not, keeps the A16 / R8 plans. The selected wide plan matches
// the oracle with both stages' activations quantized.
int check_speed_w4a8(const Case& base, std::uint32_t seed) {
    if (filtered_out(base.label)) return 0;
    namespace moe   = ops::detail::moe;
    Case c          = base;
    c.expert_policy = ops::LinearPolicy::AllowA8;
    const Layer l   = make_layer(c, seed);
    const double slots = moe::narrow_mean_slots(moe::expert_bytes_per_weight(l.weights));
    const std::int32_t narrow =
        std::max(moe::kJobColumns - 1, static_cast<int>(slots * c.experts / c.config.top_k));
    const std::int32_t wide = narrow + 1;
    const auto x = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 31, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
    const ops::ScopedPrefillRoutes profile(false);
    int failures = 0;
    // The streaming plans of the calls of 64 tokens and more that give an expert few of them.
    for (const std::int32_t t :
         std::set<std::int32_t>{std::min(moe::kJobColumns, narrow), narrow}) {
        if (t < moe::kJobColumns) { continue; }
        const auto p = moe::select_plan(l.weights, c.config, t, false);
        if (p.w4a8()) {
            std::cerr << c.label << ": the speed profile took W4A8 at T=" << t << '\n';
            ++failures;
        } else if (!p.volta_hmma) {
            const Run run = run_op(c, l, x, 0, t, residual, &p);
            failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, p),
                                    c.label + " speed-profile T=" + std::to_string(t) + " (" +
                                        moe::plan_name(p) + ")");
        }
    }
    const auto plan = moe::select_plan(l.weights, c.config, wide, false);
    // Volta has no tensor W4A8 (it runs on dp4a there): its wide calls take the HMMA stages, which
    // read the activation as f16 rows converted once (moe_volta_hmma.cu).
    if (plan.volta_hmma) {
        const Run run = run_op(c, l, x, 0, wide, residual, &plan);
        return failures + compare_run(c, l, x, residual, 0, wide, run, {false, false},
                                      c.label + " speed-profile Volta HMMA T=" +
                                          std::to_string(wide));
    }
    if (!plan.w4a8()) {
        std::cerr << c.label << ": the speed profile kept A16 at T=" << wide << '\n';
        return failures + 1;
    }
    const Run run = run_op(c, l, x, 0, wide, residual, &plan);
    // MXFP4 banks run the block-scaled MMA on MXFP8 activations where it is built (a8_stages).
    failures += compare_run(c, l, x, residual, 0, wide, run, a8_stages(c, plan),
                            c.label + " speed-profile W4A8 T=" + std::to_string(wide));
    return failures;
}

// The A8 route under a route table: a band of register-MMA stages keeps its measured schedules and
// takes an R8 gate/up on top where the rule puts it (expect_gate_up_r8), A16 past it; a band marked
// A16 ("|a16") stays A16 at every T; a band that names an R8 stage runs it, and the heuristic route
// takes the wider calls. Each executed plan matches the oracle.
int check_r8_table() {
    if (filtering()) return 0;
    namespace moe                = ops::detail::moe;
    const std::string tuned_down = "rmma.m1.n1.w1x4";
    const std::string tuned      = "rmma.m1.n1.w4x1|" + tuned_down;
    const TempDir scratch("ninferno_test_moe_r8_routes");
    const auto file        = scratch.path() / "routes.json";
    const std::string path = utf8_path(file); // the route-table API takes UTF-8
    {
        std::ofstream f(file);
        const auto entry = [](const char* format, const std::string& plan, int t_max = 16) {
            return std::string(R"({"format": ")") + format +
                   R"(", "experts": 16, "top_k": 4, "hidden": 256, "inter": 512, )" +
                   R"("bands": [[1, )" + std::to_string(t_max) + R"(, ")" + plan + R"("]]})";
        };
        f << R"({"schema": "ninferno-route-table/1", "gpu": {"class": ")" << ops::route_gpu_class()
          << R"("}, "entries": [], "moe": [)" << entry("iq3xxs", tuned) << ", "
          << entry("iq2s", tuned + "|a16") << ", "
          << entry("iq2xxs", "r8.w4r1|" + tuned_down, kDecodeWidth) << "]}";
    }
    const auto status = ops::load_route_table(path);
    if (!status.loaded) {
        std::cerr << "A8 route table: the test table did not load: " << status.message << '\n';
        return 1;
    }
    int failures = 0;
    std::uint32_t seed = 131U;
    for (const QType q : {QType::GGML_IQ3_XXS, QType::GGML_IQ2_S, QType::GGML_IQ2_XXS}) {
        Case c;
        c.label = std::string(qname(q)) + " E16 k4 (A8 table)";
        c.experts = 16; c.top_k = 4; c.hidden = 256; c.inter = 512; c.shared_inter = 0;
        c.gate_up = c.down = q;
        c.config.top_k = 4;
        c.expert_policy = ops::LinearPolicy::AllowA8;
        c.router_bias = false; c.selection_bias = false; c.expert_scale = false;
        c.expert_bias = false; c.shared_gate = false;
        c.epilogue = ops::MoeEpilogue::Store;
        const Layer l                        = make_layer(c, seed += 2);
        const auto x = random_bf16(static_cast<std::size_t>(16) * c.hidden, seed + 21, -1.0, 1.0);
        const std::vector<std::uint16_t> residual(x.size(), 0);
        for (std::int32_t t = 1; t <= 16; ++t) {
            const auto p = moe::select_plan(l.weights, c.config, t, false);
            const std::string name = moe::plan_name(p);
            const bool r8          = expect_gate_up_r8(q, c.experts, c.top_k, t);
            std::string expected;
            if (q == QType::GGML_IQ3_XXS) {
                // The measured down under an R8 gate/up.
                expected = r8 ? "r8.w4r1|" + tuned_down : tuned;
            } else if (q == QType::GGML_IQ2_S) {
                expected = tuned + "|a16";
            } else {
                // The named R8 gate/up in the band; past it the heuristic plan.
                expected = t <= kDecodeWidth           ? "r8.w4r1|" + tuned_down
                           : (p.gate_up_r8 >= 0) == r8 ? name
                           : r8                        ? "an R8 gate/up"
                                                       : "a register-MMA plan";
            }
            if (name != expected) {
                std::cerr << c.label << " T=" << t << ": plan " << name << ", expected " << expected
                          << '\n';
                ++failures;
                continue;
            }
            if (t == 2 || t == 5 || t == 10) {
                const Run run = run_op(c, l, x, 0, t, residual);
                failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, p),
                                        c.label + " T=" + std::to_string(t) + " (" + name + ")");
            }
        }
    }
    ops::clear_route_table();
    if (failures == 0) std::cout << "A8 route table: measured bands kept, |a16 honoured\n";
    return failures;
}

// The K limit of R8's shared memory: a layer of hidden 12288, whose four-slot activation passes a
// CTA's 48 KiB, keeps its gate/up on the register MMA at every T, T = 1 and 2 too (a token's bytes
// are the same at T = 1 and at kDecodeWidth), and an R8 plan for it is refused; at hidden 8192 it
// takes an R8 gate/up at each of those T. T = 2, 3 and kDecodeWidth match the oracle.
int check_r8_k_limit(std::int32_t hidden, bool fits) {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    Case c;
    c.label          = "iq2s/iq3xxs E4 k2 H" + std::to_string(hidden) + " F256 (A8, R8's K limit)";
    c.experts        = 4;
    c.top_k          = 2;
    c.hidden         = hidden;
    c.inter          = 256;
    c.shared_inter   = 0;
    c.gate_up        = QType::GGML_IQ2_S;
    c.down           = QType::GGML_IQ3_XXS;
    c.config.top_k   = 2;
    c.expert_policy  = ops::LinearPolicy::AllowA8;
    c.router_bias    = false;
    c.selection_bias = false;
    c.expert_scale   = false;
    c.expert_bias    = false;
    c.shared_gate    = false;
    c.epilogue       = ops::MoeEpilogue::Store;
    const Layer l    = make_layer(c, 141U);
    const auto x = random_bf16(static_cast<std::size_t>(kDecodeWidth) * c.hidden, 142U, -1.0, 1.0);
    const std::vector<std::uint16_t> residual(x.size(), 0);
    int failures = 0;
    for (std::int32_t t = 1; t <= kDecodeWidth; ++t) {
        const auto p = moe::select_plan(l.weights, c.config, t, false);
        const std::string label =
            c.label + " T=" + std::to_string(t) + " (" + moe::plan_name(p) + ")";
        const int down = fits && expect_down_r8(l.weights, t) ? p.gate_up_r8 : -1;
        if (moe::r8_admits(l.weights, l.weights.gate_up, t) != fits ||
            (p.gate_up_r8 >= 0) != fits || p.down_r8 != down) {
            std::cerr << label << ": expected " << (fits ? "an R8 gate/up" : "A16") << '\n';
            ++failures;
            continue;
        }
        if (t == 2 || t == 3 || t == kDecodeWidth) {
            const Run run = run_op(c, l, x, 0, t, residual);
            failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, p), label);
        }
    }
    const Run one  = run_op(c, l, x, 0, 1, residual);
    const Run wide = run_op(c, l, x, 0, kDecodeWidth, residual);
    if (fits && std::memcmp(one.out.data(), wide.out.data(), one.out.size() * 2) != 0) {
        std::cerr << c.label << ": token 0's bytes differ between T=1 and T=" << kDecodeWidth
                  << '\n';
        ++failures;
    }
    if (failures == 0) std::cout << c.label << ": one route at every width\n";
    return failures;
}

// Jobs of more slots than an R8 gate/up CTA holds in registers and shared memory (kR8NearSlots):
// with every token alike each of the top-k experts holds T slots. Every width matches the oracle,
// and every token's bytes are the one-token call's; past the SIMT router's widths, where an
// expert's slots fill several jobs and a last one of any size, every token's bytes are the first
// token's.
int check_r8_wide_jobs() {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    Case c;
    // More tasks of 32 values to quantize than the router's CTAs of eight rows have threads.
    c.label          = "q4k/q5k E8 k2 H2048 F256 (A8, every token alike)";
    c.experts        = 8;
    c.top_k          = 2;
    c.hidden         = 2048;
    c.inter          = 256;
    c.shared_inter   = 0;
    c.gate_up        = QType::GGML_Q4_K;
    c.down           = QType::GGML_Q5_K;
    c.config.top_k   = 2;
    c.expert_policy  = ops::LinearPolicy::AllowA8;
    c.router_bias    = false;
    c.selection_bias = false;
    c.expert_scale   = false;
    c.expert_bias    = false;
    c.shared_gate    = false;
    c.epilogue       = ops::MoeEpilogue::Store;
    const Layer l    = make_layer(c, 151U);
    const auto row   = static_cast<std::ptrdiff_t>(c.hidden);
    auto x           = random_bf16(static_cast<std::size_t>(kWideR8) * c.hidden, 152U, -1.0, 1.0);
    for (std::int32_t t = 1; t < kWideR8; ++t) std::copy_n(x.begin(), row, x.begin() + t * row);
    const std::vector<std::uint16_t> residual(x.size(), 0);
    int failures = 0, far = 0;
    const Run one = run_op(c, l, x, 0, 1, residual);
    for (const std::int32_t t : {2, 3, 4, 5, 6, 7, 8, 11, 22, 37, kWideR8}) {
        auto p = moe::select_plan(l.weights, c.config, t, false);
        if (t <= kDecodeWidth && p.gate_up_r8 < 0) continue;
        if (t > kDecodeWidth) {
            p.volta_hmma = false;
            p            = moe::with_r8(p, 0, p.down_r8);
        }
        far += t > moe::kR8NearSlots ? 1 : 0;
        const std::string label =
            c.label + " T=" + std::to_string(t) + " (" + moe::plan_name(p) + ")";
        const Run run = run_op(c, l, x, 0, t, residual, &p);
        failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, p), label);
        const auto& first = t <= kDecodeWidth ? one.out : run.out;
        for (std::int32_t i = 0; i < t; ++i) {
            if (!std::equal(first.begin(), first.begin() + row, run.out.begin() + i * row)) {
                std::cerr << label << ": token " << i << "'s bytes are not the first token's\n";
                ++failures;
            }
        }
    }
    if (far == 0) {
        std::cerr << c.label << ": no width ran a job past the near slots\n";
        ++failures;
    }
    if (failures == 0) std::cout << c.label << ": " << far << " widths past the near slots\n";
    return failures;
}

// The routed experts' activation policy as the loader derives it (ops::prepare_moe_weights from
// the per-expert Uses, the Qwen3.5/3.6 MoE layout): A8 only where every gate, up and down Use
// allows it. A down bank of A16Only Uses keeps the whole layer A16 (no R8 gate/up at any decode
// width); every Use AllowA8 gives AllowA8 and the R8 route. IQ2_S experts, E 4, H 256,
// F 256, a BF16 router and shared expert.
int check_expert_policy() {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    constexpr std::uint64_t E = 4, H = 256, F = 256;
    struct Parent {
        DeviceBuffer bytes;
        std::unique_ptr<WeightParent> parent;
    };
    const auto parent = [](QType q, std::uint64_t n, std::uint64_t k) {
        const std::array<std::uint64_t, 2> shape{n, k};
        const QuantLayout layout =
            q == QType::BF16 ? QuantLayout::Contiguous : ggml_published_layout(q);
        const auto g = weight_geometry(q, layout, shape);
        Parent p;
        p.bytes = DeviceBuffer(g.bytes);
        check(cudaMemset(p.bytes.p, 0, g.bytes), "zero");
        p.parent = std::make_unique<WeightParent>(
            WeightParent{g, static_cast<const std::byte*>(p.bytes.p), 0.0F});
        return p;
    };
    const auto rows = [](const Parent& p, std::uint64_t begin, std::uint64_t count,
                         std::uint64_t k) {
        return WeightView{{count, k}, {{p.parent.get(), begin * k, (begin + count) * k}}};
    };
    const Parent router = parent(QType::BF16, E, H), score = parent(QType::BF16, 1, H);
    const Parent shared_gu = parent(QType::BF16, 2 * F, H), shared_dn = parent(QType::BF16, H, F);
    const Parent gate_up = parent(QType::GGML_IQ2_S, E * 2 * F, H);
    const Parent down    = parent(QType::GGML_IQ2_S, E * H, F);
    std::vector<WeightView> gu_views, dn_views;
    for (std::uint64_t e = 0; e < E; ++e) {
        gu_views.push_back(rows(gate_up, 2 * e * F, F, H));     // gate
        gu_views.push_back(rows(gate_up, 2 * e * F + F, F, H)); // up
        dn_views.push_back(rows(down, e * H, H, F));
    }
    const WeightView router_v = rows(router, 0, E, H), score_v = rows(score, 0, 1, H);
    const WeightView sg = rows(shared_gu, 0, F, H), su = rows(shared_gu, F, F, H);
    const WeightView sd = rows(shared_dn, 0, H, F);
    ops::MoeConfig config;
    config.top_k = 2;
    int failures = 0;
    for (const auto down_policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
        std::vector<ops::WeightInput> gu_in, dn_in;
        for (const auto& v : gu_views) gu_in.push_back({v, ops::LinearPolicy::AllowA8});
        for (const auto& v : dn_views) dn_in.push_back({v, down_policy});
        const auto w = ops::prepare_moe_weights(
            {router_v, ops::LinearPolicy::A16Only}, {score_v, ops::LinearPolicy::A16Only}, gu_in,
            dn_in, {sg, ops::LinearPolicy::A16Only}, {su, ops::LinearPolicy::A16Only},
            {sd, ops::LinearPolicy::A16Only});
        const bool a8 = down_policy == ops::LinearPolicy::AllowA8;
        const std::string label =
            std::string("expert policy: gate/up AllowA8, down ") + (a8 ? "AllowA8" : "A16Only");
        if (w.expert_policy != down_policy) {
            std::cerr << label << ": the layer's expert policy is not "
                      << (a8 ? "AllowA8" : "A16Only") << '\n';
            ++failures;
        }
        for (std::int32_t t = 1; t <= kDecodeWidth; ++t) {
            const auto p = moe::select_plan(w, config, t, false);
            const int expected = a8 ? 0 : -1;
            const int down = expected >= 0 && expect_down_r8(w, t) ? expected : -1;
            if (p.gate_up_r8 != expected || p.down_r8 != down) {
                std::cerr << label << " T=" << t << ": " << moe::plan_name(p) << ", gate/up R8 "
                          << expected << " expected\n";
                ++failures;
            }
        }
    }
    // A shared gate and up of two parents (stored in two formats): a weight each.
    {
        std::vector<ops::WeightInput> gu_in, dn_in;
        for (const auto& v : gu_views) gu_in.push_back({v, ops::LinearPolicy::AllowA8});
        for (const auto& v : dn_views) dn_in.push_back({v, ops::LinearPolicy::AllowA8});
        const Parent gate = parent(QType::GGML_IQ4_XS, F, H), up = parent(QType::GGML_Q2_0, F, H);
        const auto w = ops::prepare_moe_weights(
            {router_v, ops::LinearPolicy::A16Only}, {score_v, ops::LinearPolicy::A16Only}, gu_in,
            dn_in, {rows(gate, 0, F, H), ops::LinearPolicy::AllowA8},
            {rows(up, 0, F, H), ops::LinearPolicy::AllowA8}, {sd, ops::LinearPolicy::AllowA8});
        if (w.shared_gate_up.qtype != QType::GGML_IQ4_XS || w.shared_up.qtype != QType::GGML_Q2_0 ||
            w.shared_gate_up.n != static_cast<std::int32_t>(F) ||
            w.shared_policy != ops::LinearPolicy::AllowA8 ||
            ops::moe_workspace_bytes(w, config, 1, 64) == 0) {
            std::cerr << "a shared gate and up of two formats: not a weight each\n";
            ++failures;
        }
    }
    // A Q4_0 or Q4_K frag bank under an A8 policy takes w4r1 at every T (its fragment-order
    // R8 codecs, moe_r8.cuh); an IQ3_S bank labelled ggml_frag_v1 (no frag codec; the grouped
    // kernel has no frag map for it either, so only the R8 admission is asked) stays on A16.
    for (const QType q : {QType::GGML_Q4_0, QType::GGML_Q4_K}) {
        const Parent bank = parent(q, E * 2 * F, H);
        const Parent dn   = parent(q, E * H, F);
        ops::MoeWeights w;
        w.router         = native_weight(router_v);
        w.gate_up        = native_weight(rows(bank, 0, E * 2 * F, H));
        w.down           = native_weight(rows(dn, 0, E * H, F));
        w.gate_up.layout = w.down.layout = QuantLayout::GgmlFrag;
        w.expert_policy  = ops::LinearPolicy::AllowA8;
        for (std::int32_t t = 1; t <= kDecodeWidth; ++t) {
            const auto p       = moe::select_plan(w, config, t, false);
            const int down     = expect_down_r8(w, t) ? 0 : -1;
            if (p.gate_up_r8 != 0 || p.down_r8 != down || !moe::r8_admits(w, w.gate_up, t)) {
                std::cerr << "frag " << qname(q) << " T=" << t << ": took " << moe::plan_name(p)
                          << '\n';
                ++failures;
            }
        }
    }
    {
        const Parent bank = parent(QType::GGML_IQ3_S, E * 2 * F, H);
        Weight iq3s       = native_weight(rows(bank, 0, E * 2 * F, H));
        const bool published = moe::r8_expert_supports(iq3s);
        iq3s.layout          = QuantLayout::GgmlFrag;
        if (!published || moe::r8_expert_supports(iq3s)) {
            std::cerr << "iq3s: R8 admits published " << published << ", ggml_frag_v1 "
                      << moe::r8_expert_supports(iq3s) << " (expected 1, 0)\n";
            ++failures;
        }
    }
    if (failures == 0) {
        std::cout << "expert policy: a down bank on A16Only keeps the layer A16; Q4_0 and Q4_K "
                     "frag banks take w4r1 at every T, a frag bank without frag R8 codecs stays "
                     "A16\n";
    }
    return failures;
}

// Shipped-class geometries: gpt-oss-20b-shaped (32 x 2880 top-4, MXFP4, clamped SwiGLU,
// interleaved, biases) at reduced K, and a Qwen3-30B-A3B-shaped bank (128 x 768 top-8).
Case oss_like() {
    Case c;
    c.label = "gpt-oss-like mxfp4 E32 k4";
    c.experts = 32; c.top_k = 4; c.hidden = 2880; c.inter = 256; c.shared_inter = 0;
    c.gate_up = c.down = QType::MXFP4;
    c.config.top_k = 4;
    c.config.activation = ops::MoeActivation::ClampedSwiGlu;
    c.config.gate_up_layout = ops::MoeGateUpLayout::Interleaved;
    c.router_bias = true; c.selection_bias = false; c.expert_scale = false;
    c.expert_bias = true; c.shared_gate = false;
    c.epilogue = ops::MoeEpilogue::AddResidual;
    return c;
}

// An Inkling-2-shaped bank at reduced H: 128 experts top-8, sigmoid scores with a selection
// bias, renormalized and scaled by 8, the soft-capped SITU activation, NVFP4 experts.
Case inkling2_like() {
    Case c;
    c.label        = "inkling2-like nvfp4 E128 k8 situ";
    c.experts      = 128;
    c.top_k        = 8;
    c.hidden       = 512;
    c.inter        = 192;
    c.shared_inter = 0;
    c.gate_up = c.down    = QType::NVFP4;
    c.config.top_k        = 8;
    c.config.scoring      = ops::MoeScoring::Sigmoid;
    c.config.routed_scale = 8.0F;
    c.config.activation   = ops::MoeActivation::Situ;
    c.config.alpha        = 4.0F;
    c.config.limit        = 25.0F;
    c.router_bias         = false;
    c.selection_bias      = true;
    c.expert_scale        = false;
    c.expert_bias         = false;
    c.shared_gate         = false;
    c.epilogue            = ops::MoeEpilogue::Store;
    return c;
}

// The same bank with an expert bias (uniform +-0.5) and caps small enough to bind: the bias breaks
// the fixture's gate == up rows (its code and scale patterns repeat at the 192-row offset) and
// lifts the values past both caps (alpha 0.25, limit 0.75, unequal), so a swapped alpha / limit
// (~17 %), a dropped alpha cap or a dropped limit cap (~12 %) misses the 1.5e-2 bound.
Case inkling2_capped() {
    Case c         = inkling2_like();
    c.label        = "inkling2-like nvfp4 E128 k8 situ capped";
    c.config.alpha = 0.25F;
    c.config.limit = 0.75F;
    c.expert_bias  = true;
    return c;
}

Case qwen3_like() {
    Case c;
    c.label = "qwen3-moe-like nvfp4 E128 k8";
    c.experts = 128; c.top_k = 8; c.hidden = 512; c.inter = 192; c.shared_inter = 0;
    c.gate_up = c.down = QType::NVFP4;
    c.config.top_k = 8;
    c.router_bias = false; c.selection_bias = false; c.expert_scale = false;
    c.expert_bias = false; c.shared_gate = false;
    c.epilogue = ops::MoeEpilogue::AddResidual;
    return c;
}

// A Qwen3.6-35B-A3B-shaped layer as a published int4 checkpoint keeps it (Intel AutoRound,
// GPTQ-Int4): 256 experts of 2048 x 512, top-8 softmax renormalized, SwiGLU, int4 g128 experts
// with zero points, a BF16 shared expert of width 512 behind its sigmoid gate. The Qwen3.5
// engine runs such a layer on this Op (SparseMoe has no int4 route).
Case qwen36_a3b_u4(QType format, QType shared) {
    Case c;
    c.label = std::string("qwen3.6-35b-a3b-like ") + (format == QType::U4_G128_ZP_FP16 ? "u4 g128" : "u4 g32") +
              (shared == QType::BF16 ? ", bf16 shared" : ", u4 shared") + " E256 k8";
    c.experts = 256; c.top_k = 8; c.hidden = 2048; c.inter = 512; c.shared_inter = 512;
    c.gate_up = c.down = format;
    c.shared_format = shared;
    c.config.top_k = 8;
    c.router_bias = false; c.selection_bias = false; c.expert_scale = false;
    c.expert_bias = false; c.shared_gate = true;
    c.epilogue = ops::MoeEpilogue::AddResidual;
    return c;
}

// The exact profile's two tiles, of eight columns for a round's experts and of 32 for a prompt's
// (64 for a bank of K 256), add a token up in one order: the same call on either gives the same
// bytes, in every format its banks may have. The plans are those the profile makes for a call of
// 32 tokens and of 2,048.
int check_exact_tiles() {
    if (filtering()) return 0;
    namespace mo       = ops::detail::moe;
    int failures       = 0;
    std::uint32_t seed = 311U;
    for (const QType q :
         {QType::MXFP4, QType::NVFP4, QType::BF16, QType::FP8_E4M3FN_ROW_BF16, QType::GGML_Q4_K,
          QType::GGML_Q6_K, QType::GGML_IQ2_S, QType::GGML_IQ3_XXS, QType::GGML_IQ3_S,
          QType::GGML_IQ4_XS, QType::GGML_IQ4_NL}) {
        // IQ4_NL ends in a half step here, once at each short Down split.
        const auto shapes = q == QType::GGML_IQ4_NL
                                ? std::array{std::pair{512, 704}, std::pair{512, 1856}}
                                : std::array{std::pair{512, 256}, std::pair{2048, 512}};
        for (const auto [hidden, inter] : shapes) {
            Case c    = qwen3_like();
            c.hidden  = hidden;
            c.inter   = inter;
            c.gate_up = c.down = q;
            c.expert_bias      = q == QType::GGML_IQ4_NL && inter == 704;
            const Layer l      = make_layer(c, ++seed);
            const ops::ScopedInvariantRoutes invariant(true);
            const mo::MoePlan round  = mo::select_plan(l.weights, c.config, 32, false);
            const mo::MoePlan prompt = mo::select_plan(l.weights, c.config, 2048, false);
            const std::string label  = std::string(qname(q)) + " " + std::to_string(hidden) + "x" +
                                      std::to_string(inter) + " " + mo::plan_name(round) + " and " +
                                      mo::plan_name(prompt);
            if (round.job_columns != 8 || prompt.job_columns < 32) {
                std::cerr << "exact tiles " << label
                          << ": not a tile of eight columns and a wide one\n";
                ++failures;
                continue;
            }
            constexpr std::int32_t kTokens = 33;
            const std::size_t values       = static_cast<std::size_t>(kTokens) * c.hidden;
            const auto x                   = random_bf16(values, seed + 31, -1.0, 1.0);
            const auto residual            = random_bf16(values, seed + 32, -2.0, 2.0);
            if (run_op(c, l, x, 0, kTokens, residual, &round).out !=
                run_op(c, l, x, 0, kTokens, residual, &prompt).out) {
                std::cerr << "exact tiles " << label << ": the bytes differ\n";
                ++failures;
            }
        }
    }
    if (failures == 0) {
        std::cout << "exact profile: narrow and wide tiles, eleven formats, byte-identical\n";
    }
    return failures;
}

int check_table_plans() {
    if (filtering()) return 0;
    const TempDir scratch("ninferno_test_moe_routes");
    const auto file        = scratch.path() / "routes.json";
    const std::string path = utf8_path(file); // the route-table API takes UTF-8
    {
        std::ofstream f(file);
        f << R"({"schema": "ninferno-route-table/1", "gpu": {"class": ")" << ops::route_gpu_class()
          << R"("}, "entries": [], "moe": [
  {"format": "mxfp4", "experts": 32, "top_k": 4, "hidden": 2880, "inter": 256,
   "bands": [[1, 16, "rmma.m1.n1.w4x1|rmma.m1.n1.w4x1"]],
   "prefill": "rmma.m1.n4.w4x1|rmma.m1.n4.w4x1"},
  {"format": "nvfp4", "experts": 128, "top_k": 8, "hidden": 512, "inter": 192,
   "prefill": "rmma.m1.n8.w4x1|rmma.m1.n4.w4x1"}]})";
    }
    const auto status = ops::load_route_table(path);
    int failures = 0;
    if (!status.loaded) {
        std::cerr << "route-table plans: the test table did not load: " << status.message << '\n';
        return 1;
    }
    const struct {
        Case c;
        std::uint32_t seed;
        std::int32_t tokens;
        bool prefill;
        const char* plan;
    } cases[] = {{oss_like(), 83U, 8, false, "rmma.m1.n1.w4x1|rmma.m1.n1.w4x1"},
                 // What is left of a prompt for a last call plans as the prompt's other calls do.
                 {oss_like(), 83U, 8, true, "rmma.m1.n4.w4x1|rmma.m1.n4.w4x1"},
                 {oss_like(), 83U, 300, true, "rmma.m1.n4.w4x1|rmma.m1.n4.w4x1"},
                 {qwen3_like(), 85U, 300, true, "rmma.m1.n8.w4x1|rmma.m1.n4.w4x1"}};

    for (const auto& k : cases) {
        const Layer l = make_layer(k.c, k.seed);
        const auto plan = ops::detail::moe::plan_name(
            ops::detail::moe::select_plan(l.weights, k.c.config, k.tokens, k.prefill));
        // A prompt's NVFP4 experts take the FP16 tile on RTX 30 and 40, whatever a table measured.
        if (plan != k.plan && plan.find("|fp16") == std::string::npos) {
            std::cerr << k.c.label << " T=" << k.tokens << (k.prefill ? " of a prompt" : "")
                      << ": the table is not steering (" << plan << ")\n";
            ++failures;
        }
    }
    for (const Case& base : {oss_like(), qwen3_like()}) {
        Case c = base;
        c.label += " (table)";
        const ops::ScopedPrefillRoutes profile(true);
        failures += check_case(c, 83U, {1, 8, 17, 300});
        failures += check_invariance(c, 84U);
    }
    {
        // The invariant profile ignores the table: the streaming K split at every width.
        const Layer l = make_layer(oss_like(), 83U);
        const ops::ScopedInvariantRoutes invariant(true);
        const struct {
            std::int32_t tokens;
            const char* plan;
        } expected[] = {{1, "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1"},
                        {8, "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1"},
                        {64, "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1"}, // eight rows an expert
                        {300, "rmma.m1.n4.w1x8|rmma.m1.n8.w4x1"}};
        for (const auto& e : expected) {
            for (const bool prefill : {false, true}) {
                const auto plan = ops::detail::moe::plan_name(
                    ops::detail::moe::select_plan(l.weights, oss_like().config, e.tokens, prefill));
                if (plan != e.plan) {
                    std::cerr << "invariant profile T=" << e.tokens << ": plan " << plan
                              << " is not the streaming split\n";
                    ++failures;
                }
            }
        }
        failures += check_invariant_profile(oss_like(), 86U);
        // A router of 256 rows runs these widths on tiles of 8, 32 and 64 columns, by the board's
        // SMs (moe.cpp router_tile): the same bytes on each.
        Case routed    = qwen3_like();
        routed.label   = "qwen3-moe-like nvfp4 E256 k8";
        routed.experts = 256;
        failures += check_invariance(routed, 88U);
    }
    ops::clear_route_table();
    return failures;
}

const char* qname(QType q) {
    switch (q) {
    case QType::BF16: return "bf16";
    case QType::FP8_E4M3FN_ROW_BF16: return "fp8";
    case QType::NVFP4: return "nvfp4";
    case QType::MXFP4: return "mxfp4";
    case QType::Q4_G64_FP16: return "q4";
    case QType::Q5_G64_FP16: return "q5";
    case QType::Q6_G64_FP16: return "q6";
    case QType::Q8_G32_FP16: return "q8";
    case QType::FP8_E4M3FN_ROW_F32: return "fp8r32";
    case QType::U4_G128_ZP_FP16: return "u4zp";
    case QType::U4_G32_ZP_FP16: return "u4zp32";
    case QType::U4_G64_ZP_FP16: return "u4zp64";
    case QType::GGML_Q4_K: return "q4k";
    case QType::GGML_Q5_K: return "q5k";
    case QType::GGML_Q6_K: return "q6k";
    case QType::GGML_Q3_K: return "q3k";
    case QType::GGML_Q2_K: return "q2k";
    case QType::GGML_IQ4_XS: return "iq4xs";
    case QType::GGML_IQ3_XXS: return "iq3xxs";
    case QType::GGML_IQ3_S: return "iq3s";
    case QType::GGML_Q4_0: return "q40";
    case QType::GGML_Q4_1: return "q41";
    case QType::GGML_Q5_0: return "q50";
    case QType::GGML_Q5_1: return "q51";
    case QType::GGML_IQ4_NL: return "iq4nl";
    case QType::GGML_IQ2_XXS: return "iq2xxs";
    case QType::GGML_IQ2_XS: return "iq2xs";
    case QType::GGML_IQ2_S: return "iq2s";
    case QType::GGML_IQ1_S: return "iq1s";
    case QType::GGML_IQ1_M: return "iq1m";
    case QType::GGML_TQ1_0: return "tq10";
    case QType::GGML_TQ2_0: return "tq20";
    case QType::GGML_Q1_0: return "q10";
    case QType::GGML_Q2_0: return "q20";
    default: return "?";
    }
}

// Static fan-ins and adjacent dynamic values. Expert slots are deliberately
// out of order. Exercise store, shared and gated shared with and without a residual.
int check_combine_order(int tokens, int hidden) {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    DeviceContext context;
    for (int k = 1; k <= 16; ++k) {
        const int slots = tokens * k;
        std::vector<std::uint16_t> y(slots * hidden), out(tokens * hidden), expected(out.size());
        std::vector<std::uint16_t> shared(out.size()), gate(tokens);
        // Sigmoid(0) is 1/2, and sigmoid(32) rounds to 1 in FP32.
        // Vary the logit by token without depending on CPU vs GPU exp rounding.
        for (int t = 0; t < tokens; ++t) gate[t] = to_bf16(t % 2 == 0 ? 0.0 : 32.0);
        std::vector<int> index(slots);
        std::vector<float> weights(slots);
        for (int i = 0; i < slots; ++i) {
            index[i]   = slots - i - 1;
            weights[i] = float(i + 1) / 37.0f;
            for (int c = 0; c < hidden; ++c) {
                y[i * hidden + c] = to_bf16(((13 * i + 19 * c) % 47 - 23) * 0.125);
            }
        }
        const auto upload = [&](const auto& values) {
            DeviceBuffer b(values.size() * sizeof(values[0]));
            check(cudaMemcpyAsync(b.p, values.data(), b.bytes, cudaMemcpyHostToDevice,
                                  context.stream),
                  "combine input");
            return b;
        };
        auto dy = upload(y), di = upload(index), dw = upload(weights), dg = upload(gate);
        for (int flags = 0; flags < 6; ++flags) {
            const bool with_shared = flags >= 2;
            const bool gated       = (flags & 2) != 0;
            for (int i = 0; i < tokens * hidden; ++i) {
                shared[i] = to_bf16((i % 5 - 2) * 0.25);
                out[i]    = to_bf16((i % 11 - 5) * 0.03125);
                float sum = 0.0f;
                for (int j = 0; j < k; ++j) {
                    const int at = (i / hidden) * k + j;
                    const float x =
                        static_cast<float>(from_bf16(y[index[at] * hidden + i % hidden]));
                    sum = std::fma(weights[at], x, sum);
                }
                if (with_shared) {
                    const float scale = gated && gate[i / hidden] == 0 ? 0.5f : 1.0f;
                    sum = std::fma(scale, static_cast<float>(from_bf16(shared[i])), sum);
                }
                if (flags & 1) sum += static_cast<float>(from_bf16(out[i]));
                expected[i] = to_bf16(sum);
            }
            auto ds = upload(shared), result = upload(out);
            const moe::CombineArgs args{dy.p,
                                        static_cast<const int*>(di.p),
                                        static_cast<const float*>(dw.p),
                                        with_shared ? ds.p : nullptr,
                                        gated ? dg.p : nullptr,
                                        result.p,
                                        hidden,
                                        k,
                                        tokens,
                                        flags & 1,
                                        0};
            moe::launch_combine(args, context.stream);
            check(cudaMemcpyAsync(out.data(), result.p, result.bytes, cudaMemcpyDeviceToHost,
                                  context.stream),
                  "combine");
            context.synchronize();
            if (out != expected) {
                std::cerr << "slot combine mismatch at T=" << tokens << " H=" << hidden
                          << " k=" << k << " flags=" << flags << '\n';
                return 1;
            }
        }
    }
    return 0;
}

} // namespace

// The load-time tuner (ops::tune_moe): its plans are in place after it runs and moe() takes them
// (moe()'s bytes are its selected plan's), the cache gives the same plans back to a process that
// forgot them without timing again, and TuneMode::Off, the default, tunes nothing.
int check_tuner() {
    if (filtering()) return 0;
    namespace mo = ops::detail::moe;
    int failures   = 0;
    const TempDir scratch("ninferno_test_moe_tune");
    const auto& dir = scratch.path();
    const auto path = dir / "moe_tune.json";
    ops::set_moe_tune(TuneMode::On, dir);
    Case c;
    c.label   = "tuner q4_k E32 k4";
    c.experts = 32; c.top_k = 4; c.hidden = 512; c.inter = 256; c.shared_inter = 0;
    c.gate_up = c.down = QType::GGML_Q4_K;
    c.config.top_k = 4;
    c.router_bias = false; c.selection_bias = false; c.expert_scale = false;
    c.expert_bias = false; c.shared_gate = false;
    c.epilogue = ops::MoeEpilogue::Store;
    const Layer l = make_layer(c, 4242U);
    constexpr std::int32_t kWidths = 8;
    const auto fail = [&](const std::string& what) {
        std::cerr << "tuner: " << what << '\n';
        ++failures;
    };
    mo::clear_tuned_plans();
    const auto first = ops::tune_moe(l.weights, c.config, kWidths, nullptr);
    if (!first.ran || first.cached || !std::filesystem::exists(path)) {
        fail("the first tune did not time and write its cache: " + first.summary);
    }
    const auto x = random_bf16(static_cast<std::size_t>(kWidths) * c.hidden, 99U, -1.0, 1.0);
    std::vector<std::string> names;
    for (std::int32_t t = 1; t <= kWidths; ++t) {
        const auto plan = mo::select_plan(l.weights, c.config, t, false);
        names.push_back(mo::plan_name(plan));
        const auto chosen = run_op(c, l, x, 0, t, {});
        const auto named  = run_op(c, l, x, 0, t, {}, &plan);
        if (chosen.out != named.out) {
            fail("T=" + std::to_string(t) + ": moe() is not its selected plan " + names.back());
        }
    }
    mo::clear_tuned_plans();
    const auto second = ops::tune_moe(l.weights, c.config, kWidths, nullptr);
    if (!second.ran || !second.cached) { fail("the second tune did not read the cache: " + second.summary); }
    for (std::int32_t t = 1; t <= kWidths; ++t) {
        const auto name = mo::plan_name(mo::select_plan(l.weights, c.config, t, false));
        if (name != names[static_cast<std::size_t>(t - 1)]) {
            fail("T=" + std::to_string(t) + ": the cached plan " + name + " is not the tuned " +
                 names[static_cast<std::size_t>(t - 1)]);
        }
    }
    // A cache entry timed against another default (a pick file or route table changed since), or
    // one written before the defaults were kept, is timed again (#1115).
    const auto rewrite_cache = [&](const auto& edit) {
        nlohmann::json j;
        {
            std::ifstream in(path);
            in >> j;
        }
        for (auto& [key, entry] : j["layers"].items()) { edit(entry); }
        std::ofstream(path) << j.dump();
        mo::clear_tuned_plans(); // the next tune reads the file again
        return ops::tune_moe(l.weights, c.config, kWidths, nullptr);
    };
    const auto moved = rewrite_cache([](nlohmann::json& e) { e["base"]["1"] = "not-the-default"; });
    if (!moved.ran || moved.cached) {
        fail("a cache timed against another default was taken: " + moved.summary);
    }
    const auto older = rewrite_cache([](nlohmann::json& e) { e.erase("base"); });
    if (!older.ran || older.cached) {
        fail("a cache without its defaults was taken: " + older.summary);
    }
    mo::clear_tuned_plans();
    const auto again = ops::tune_moe(l.weights, c.config, kWidths, nullptr);
    if (!again.ran || !again.cached) {
        fail("the retimed cache was not read back: " + again.summary);
    }
    mo::clear_tuned_plans();
    ops::set_moe_tune(TuneMode::Off, {});
    const auto off = ops::tune_moe(l.weights, c.config, kWidths, nullptr);
    if (off.ran) { fail("TuneMode::Off tuned"); }
    mo::clear_tuned_plans();
    std::cout << "tuner: " << first.summary << '\n';
    return failures;
}

// A mapped mailbox with all header words already at the expected sequence.
// No CPU worker. A zero sequence leaves every output word untouched.
int check_cpu_merge_packets() {
    const DeviceContext dev;
    const auto s = dev.stream;
    DeviceBuffer state(2 * sizeof(unsigned));
    for (int count : {2048, 2052, 4095, 8192, 8196, 16384})
        for (int shift : {0, 1, 2}) {
            const int offset        = 16 + (shift == 1);
            const std::size_t plane = 4096 + (shift == 2 ? 4 : 0);
            PinnedHostBuffer box(plane + count * sizeof(float));
            std::memset(box.data(), 0x22, plane);
            auto* values = reinterpret_cast<float*>(static_cast<std::uint8_t*>(box.data()) + plane);
            std::vector<std::uint16_t> data(offset + count + 16, 0x55aa);
            for (int i = 0; i < count; ++i) {
                data[offset + i] = to_bf16((i % 31 - 15) / 16.0);
                values[i]        = (i % 47 - 23) / 64.f;
            }
            DeviceBuffer output(data.size() * sizeof(std::uint16_t));
            for (unsigned seq : {0U, 0x22222222U}) {
                const unsigned stamp[2] = {seq, seq};
                check(cudaMemcpyAsync(state.p, stamp, sizeof(stamp), cudaMemcpyHostToDevice, s),
                      "sequence");
                check(
                    cudaMemcpyAsync(output.p, data.data(), output.bytes, cudaMemcpyHostToDevice, s),
                    "out");
                ops::detail::moe::launch_cpu_merge(
                    box.device(), plane, static_cast<unsigned*>(state.p),
                    static_cast<std::uint16_t*>(output.p) + offset, 1, count, s);
                auto received = data, want = data;
                check(cudaMemcpyAsync(received.data(), output.p, output.bytes,
                                      cudaMemcpyDeviceToHost, s),
                      "merge result");
                check(cudaStreamSynchronize(s), "mailbox merge");
                if (seq)
                    for (int i = 0; i < count; ++i)
                        want[offset + i] = to_bf16(from_bf16(data[offset + i]) + values[i]);
                if (received != want) {
                    std::cerr << "CPU merge differs at " << count << " outputs\n";
                    return 1;
                }
            }
        }
    return 0;
}

// What the companion of a graph is told of a call's experts: one column's top_k, for two columns
// those of either, for many all of them.
int check_expected_bytes() {
    ops::MoeWeights w;
    w.router.n              = 64;
    w.gate_up.payload_bytes = 64 * 3000;
    w.down.payload_bytes    = 64 * 1000;
    ops::MoeConfig c;
    c.top_k      = 8;
    int failures = 0;
    for (const auto& [tokens, experts] :
         {std::pair<std::int32_t, std::uint64_t>{1, 8}, {2, 15}, {4096, 64}}) {
        const std::uint64_t got = ops::moe_expected_bytes(w, c, tokens), want = experts * 4000;
        if (got + 1 >= want && got <= want) continue; // a sum of doubles, cut to whole bytes
        std::cerr << "expected bytes of " << tokens << " columns: " << got << ", not " << want
                  << '\n';
        ++failures;
    }
    return failures;
}

// A layer tells the companion of the graph it is captured in as much.
int check_told_bytes() {
    if (filtering()) return 0;
    Case c;
    c.label   = "told bytes";
    c.experts = 32;
    c.top_k   = 4;
    c.hidden  = 256;
    c.inter   = 256;
    c.gate_up = c.down = QType::GGML_Q4_K;
    c.shared_inter     = 0;
    c.config.top_k     = c.top_k;
    c.router_bias = c.selection_bias = c.expert_scale = c.expert_bias = c.shared_gate = false;
    c.epilogue    = ops::MoeEpilogue::Store;
    const Layer l = make_layer(c, 20261225U);
    const auto x  = random_bf16(static_cast<std::size_t>(3) * c.hidden, 7, -1.0, 1.0);
    WeightWalk walk(WeightWalkShape{.blocks = 1, .warps = 1, .ahead_bytes = 1});
    walk.begin(nullptr);
    (void)run_op(c, l, x, 0, 3, {});
    const std::uint64_t told = WeightWalk::passed(nullptr);
    walk.abandon();
    if (told == ops::moe_expected_bytes(l.weights, c.config, 3) && told > 0) return 0;
    std::cerr << "a layer told " << told << " bytes\n";
    return 1;
}

// The standalone prompt kernel must agree with selecting each row alone.
// Include partial lanes, tied scores and both forms of routing.
int check_staged_scores() {
    namespace mo = ops::detail::moe;
    const DeviceContext dev;
    const auto s         = dev.stream;
    constexpr int tokens = 23;
    for (int e : {257, 384, 512}) {
        DeviceBuffer logits(tokens * e * sizeof(float)), bias(e * sizeof(float)),
            scales(bias.bytes);
        std::vector<float> input(tokens * e), b(e), f(e);
        for (int i = 0; i < tokens * e; ++i)
            input[i] = static_cast<float>((i * 73) % 41 - 20) / 8.f;
        for (int i = 0; i < e; ++i) {
            b[i] = static_cast<float>(i % 5 - 2) / 16.f;
            f[i] = static_cast<float>(i % 7 + 1) / 4.f;
        }
        check(cudaMemcpyAsync(logits.p, input.data(), logits.bytes, cudaMemcpyHostToDevice, s),
              "logits");
        check(cudaMemcpyAsync(bias.p, b.data(), bias.bytes, cudaMemcpyHostToDevice, s), "bias");
        check(cudaMemcpyAsync(scales.p, f.data(), scales.bytes, cudaMemcpyHostToDevice, s),
              "scale");
        for (int k : {7, 8, 10, 16, 24, 32})
            for (int kind = 0; kind < 4; ++kind) {
                const int count = tokens * k;
                DeviceBuffer ids(2 * count * sizeof(int)), weights(2 * count * sizeof(float));
                mo::SelectArgs a{};
                a.ids         = static_cast<int*>(ids.p);
                a.weights     = static_cast<float*>(weights.p);
                a.logits      = static_cast<float*>(logits.p);
                a.tokens      = tokens;
                a.top_k       = k;
                a.experts     = e;
                a.sigmoid     = kind & 1;
                a.renormalize = kind < 2;
                if (kind >= 2) {
                    a.selection_bias = static_cast<float*>(bias.p);
                    a.expert_scale   = static_cast<float*>(scales.p);
                }
                mo::launch_select(a, s);
                a.tokens = 1;
                a.ids += count;
                a.weights += count;
                for (int t = 0; t < tokens; ++t) {
                    mo::launch_select(a, s);
                    a.logits += e;
                    a.ids += k;
                    a.weights += k;
                }
                std::vector<int> picks(2 * count);
                std::vector<float> values(2 * count);
                check(cudaMemcpyAsync(picks.data(), ids.p, ids.bytes, cudaMemcpyDeviceToHost, s),
                      "ids");
                check(cudaMemcpyAsync(values.data(), weights.p, weights.bytes,
                                      cudaMemcpyDeviceToHost, s),
                      "weights");
                check(cudaStreamSynchronize(s), "score exchange");
                if (std::memcmp(picks.data(), picks.data() + count, ids.bytes / 2) ||
                    std::memcmp(values.data(), values.data() + count, weights.bytes / 2)) {
                    std::cerr << "standalone prompt scores changed at E=" << e << " K=" << k
                              << '\n';
                    return 1;
                }
            }
    }
    return 0;
}

int check_projected_selection() {
    if (filtering()) return 0;
    namespace mo         = ops::detail::moe;
    constexpr int tokens = 37, experts = 512, picks = 10;
    std::vector<std::uint16_t> logits(tokens * experts);
    for (int i = 0; i < tokens * experts; ++i)
        logits[i] = to_bf16(i / experts % 2 ? 0. : ((17 * i) % 37 - 18) / 16.);
    DeviceBuffer input(logits.size() * 2), wide(logits.size() * 4), ids(2 * tokens * picks * 4),
        weights(ids.bytes);
    const auto stream = cudaStreamPerThread;
    check(cudaMemcpyAsync(input.p, logits.data(), input.bytes, cudaMemcpyHostToDevice, stream),
          "projected input");
    mo::GemmArgs g{};
    g.tokens  = tokens;
    g.rows    = experts;
    g.x       = input.p;
    g.out_f32 = static_cast<float*>(wide.p);
    mo::SelectArgs a;
    a.logits  = g.out_f32;
    a.tokens  = tokens;
    a.experts = experts;
    a.top_k   = picks;
    a.sigmoid = 1;
    a.ids     = static_cast<int*>(ids.p);
    a.weights = static_cast<float*>(weights.p);
    mo::launch_projected_router(g, stream);
    mo::launch_select(a, stream);
    a.ids += tokens * picks;
    a.weights += tokens * picks;
    if (!mo::try_projected_selection(a, g, stream)) return 1;
    std::vector<int> order(2 * tokens * picks);
    std::vector<float> gain(2 * tokens * picks);
    check(cudaMemcpyAsync(order.data(), ids.p, ids.bytes, cudaMemcpyDeviceToHost, stream),
          "projected IDs");
    check(cudaMemcpyAsync(gain.data(), weights.p, weights.bytes, cudaMemcpyDeviceToHost, stream),
          "projected weights");
    check(cudaStreamSynchronize(stream), "projected selection");
    if (std::memcmp(order.data(), order.data() + tokens * picks, ids.bytes / 2) ||
        std::memcmp(gain.data(), gain.data() + tokens * picks, weights.bytes / 2)) {
        std::cerr << "projected selection differs\n";
        return 1;
    }
    return 0;
}

// The selection and plan of a short call in one launch (route_short_kernel up to 256 experts,
// select_plan_kernel past them) against the separate selection and the CTA plan: the same ids,
// weights, slots and job list, bit for bit. Ties (logits from a few levels), NaN and infinities
// among the logits, and narrow jobs (an expert's run cut in several) included.
int check_short_plan() {
    if (filtering()) return 0;
    namespace mo = ops::detail::moe;
    int failures = 0;
    failures += check_staged_scores();
    std::mt19937 rng(20261001U);
    constexpr int kMaxT = 16, kMaxA = kMaxT * 8;
    float* logits = nullptr;
    int* ints     = nullptr;
    float* w      = nullptr;
    float* bias   = nullptr;
    // ids, slot_of, packed_token, job_expert, job_begin, job_count, job_total; two copies.
    constexpr int kInts = 6 * kMaxA + 1;
    check(cudaMalloc(&logits, sizeof(float) * kMaxT * 512), "malloc logits");
    check(cudaMalloc(&ints, sizeof(int) * 2 * kInts), "malloc ints");
    check(cudaMalloc(&w, sizeof(float) * 2 * kMaxA), "malloc weights");
    check(cudaMalloc(&bias, sizeof(float) * 512), "malloc bias");
    {
        std::normal_distribution<float> normal(0.0F, 0.5F);
        std::vector<float> host(512);
        for (auto& v : host) v = normal(rng);
        check(cudaMemcpy(bias, host.data(), sizeof(float) * host.size(), cudaMemcpyHostToDevice),
              "copy bias");
    }
    int cases = 0;
    for (const int experts : {8, 37, 64, 128, 200, 256, 512}) {
        for (const int top_k : {1, 2, 4, 6, 8}) {
            if (top_k > experts) continue;
            for (int tokens = 1; tokens <= kMaxT && tokens * top_k <= kMaxA; ++tokens) {
                for (const int columns : {mo::kJobColumns, 8, 2, 1}) {
                    // T=8, k=4 is exactly one warp and one job per expert. T=9
                    // crosses the job boundary, even when k=2 fits in a warp.
                    if (columns == 8 && tokens != 8 && tokens != 9) continue;
                    for (const int scoring : {0, 1, 2})
                        for (const char* kind : {"plain", "ties", "special"}) {
                            std::vector<float> host(static_cast<std::size_t>(tokens) * experts);
                            std::uniform_int_distribution<int> level(0, 3);
                            std::normal_distribution<float> normal(0.0F, 2.0F);
                            for (auto& v : host)
                                v = kind[0] == 't' ? 0.5F * static_cast<float>(level(rng))
                                                   : normal(rng);
                            if (kind[0] == 's') {
                                constexpr float kInf  = std::numeric_limits<float>::infinity();
                                const float special[] = {std::numeric_limits<float>::quiet_NaN(),
                                                         -kInf, kInf};
                                for (std::size_t i = rng() % 7; i < host.size();
                                     i += 1 + rng() % 40) {
                                    host[i] = special[rng() % 3];
                                }
                            }
                            check(cudaMemcpy(logits, host.data(), sizeof(float) * host.size(),
                                             cudaMemcpyHostToDevice),
                                  "copy logits");
                            check(cudaMemset(ints, 0xff, sizeof(int) * 2 * kInts), "clear ints");
                            std::vector<int> out[2];
                            for (int arm = 0; arm < 2; ++arm) {
                                int* base = ints + arm * kInts;
                                mo::SelectArgs s;
                                s.logits  = logits;
                                s.experts = experts;
                                s.top_k   = top_k;
                                s.tokens  = tokens;
                                s.ids     = base;
                                s.weights = w + arm * kMaxA;
                                // softmax; sigmoid with a selection bias and a routed scale
                                // (Nemotron); sigmoid without them.
                                s.sigmoid        = scoring != 0;
                                s.selection_bias = scoring == 1 ? bias : nullptr;
                                s.routed_scale   = scoring == 1 ? 2.5F : 1.0F;
                                mo::PlanArgs p;
                                p.ids          = base;
                                p.assignments  = tokens * top_k;
                                p.top_k        = top_k;
                                p.experts      = experts;
                                p.job_columns  = columns;
                                p.slot_of      = base + kMaxA;
                                p.packed_token = base + 2 * kMaxA;
                                p.job_expert   = base + 3 * kMaxA;
                                p.job_begin    = base + 4 * kMaxA;
                                p.job_count    = base + 5 * kMaxA;
                                p.job_total    = base + 6 * kMaxA;
                                if (arm == 0) {
                                    mo::launch_select(s, nullptr);
                                    mo::launch_plan(p, nullptr);
                                } else {
                                    mo::launch_select_plan(s, p, nullptr);
                                }
                                out[arm].resize(kInts + kMaxA);
                                check(cudaMemcpy(out[arm].data(), base, sizeof(int) * kInts,
                                                 cudaMemcpyDeviceToHost),
                                      "copy plan");
                                check(cudaMemcpy(out[arm].data() + kInts, w + arm * kMaxA,
                                                 sizeof(float) * kMaxA, cudaMemcpyDeviceToHost),
                                      "copy weights");
                            }
                            ++cases;
                            // A NaN weight's bits are the arithmetic's own.
                            for (auto& o : out) {
                                for (int i = kInts; i < kInts + kMaxA; ++i) {
                                    if ((o[i] & 0x7fffffff) > 0x7f800000) o[i] = 0x7fc00000;
                                }
                            }
                            if (out[0] != out[1]) {
                                ++failures;
                                std::cout << "FAIL short plan E" << experts << " k" << top_k << " T"
                                          << tokens << " columns " << columns << " scoring "
                                          << scoring << ' ' << kind << '\n';
                            }
                        }
                }
            }
        }
    }
    check(cudaFree(logits), "free");
    check(cudaFree(ints), "free");
    check(cudaFree(w), "free");
    check(cudaFree(bias), "free");
    std::cout << "short plan: " << cases << " cases, " << failures << " failures\n";
    return failures;
}

// The routing router (launch_router_simt with select and plan: a CTA of its grid waits for the
// logits, selects on its warps and plans) against the router's logits selected and planned by the
// standalone kernels (launch_select, launch_plan), bit for bit: the ids, weights and the whole
// plan; and the words the logits were left in are zero again. Every expert count up to the routing
// bound (256), top-k 1..8, one to eight tokens, the three scorings, with and without an expert
// scale, and ties: router rows repeated, so whole groups of experts share a logit and the lower id
// must win; and rows of zeros, whose logits are +0.
int check_router_route(int H) {
    if (filtering()) return 0;
    namespace mo        = ops::detail::moe;
    int failures        = 0;
    int cases           = 0;
    constexpr int kMaxE = 256, kMaxT = mo::kRouterSimtMaxTokens, kMaxA = 64;
    constexpr int kInts = 6 * kMaxA + 1;
    std::mt19937 rng(20261204U);
    std::uint16_t* w = nullptr;
    std::uint16_t* x = nullptr;
    float* logits    = nullptr;
    float* weights   = nullptr;
    float* bias      = nullptr;
    float* scale     = nullptr;
    int* ints        = nullptr;
    check(cudaMalloc(&w, sizeof(std::uint16_t) * kMaxE * H), "malloc router");
    check(cudaMalloc(&x, sizeof(std::uint16_t) * kMaxT * H), "malloc x");
    check(cudaMalloc(&logits, sizeof(float) * 2 * kMaxT * kMaxE), "malloc logits");
    check(cudaMalloc(&weights, sizeof(float) * 2 * kMaxA), "malloc weights");
    check(cudaMalloc(&bias, sizeof(float) * kMaxE), "malloc bias");
    check(cudaMalloc(&scale, sizeof(float) * kMaxE), "malloc scale");
    check(cudaMalloc(&ints, sizeof(int) * 2 * kInts), "malloc ints");
    check(cudaMemset(logits, 0, sizeof(float) * 2 * kMaxT * kMaxE), "zero logits");
    // On complete turns, use binary fractions whose dot products are exact in FP32.
    // Even 2304 terms of magnitude 64 * 64 use fewer than 24 significant bits.
    std::uniform_int_distribution<int> exact(-64, 64);
    std::vector<std::uint16_t> xs(static_cast<std::size_t>(kMaxT) * H);
    {
        std::normal_distribution<float> normal(0.0F, 0.5F);
        std::uniform_real_distribution<float> uniform(0.5F, 2.0F);
        std::vector<float> b(kMaxE), sc(kMaxE);
        for (auto& v : b) v = normal(rng);
        for (auto& v : sc) v = uniform(rng);
        check(cudaMemcpy(bias, b.data(), sizeof(float) * kMaxE, cudaMemcpyHostToDevice), "bias");
        check(cudaMemcpy(scale, sc.data(), sizeof(float) * kMaxE, cudaMemcpyHostToDevice), "scale");
        for (auto& v : xs) v = to_bf16(H == 512 ? normal(rng) : exact(rng) / 128.0);
        check(cudaMemcpy(x, xs.data(), sizeof(std::uint16_t) * xs.size(), cudaMemcpyHostToDevice),
              "x");
    }
    for (const int experts : {8, 64, 100, 128, 200, 256}) {
        if (H != 512 && experts < 100) continue;
        for (const int ties : {0, 1, 2, 3}) {
            // Ties: 1, 8 distinct rows each repeated over a run of experts (ties within a lane's
            // group); 2, row e repeats row e % 64 (ties between groups: broken by the lower id);
            // 3, every other row is zero.
            std::normal_distribution<float> normal(0.0F, 0.08F);
            std::vector<std::uint16_t> rows(static_cast<std::size_t>(experts) * H);
            for (int e = 0; e < experts; ++e) {
                const int copy = ties == 1 && e % 8 != 0 ? e - e % 8
                                 : ties == 2 && e >= 64  ? e % 64
                                                         : e;
                for (int i = 0; i < H; ++i) {
                    rows[static_cast<std::size_t>(e) * H + i] =
                        ties == 3 && e % 2 == 0 ? std::uint16_t{0}
                        : copy != e             ? rows[static_cast<std::size_t>(copy) * H + i]
                                    : to_bf16(H == 512 ? normal(rng) : exact(rng) / 512.0);
                }
            }
            check(cudaMemcpy(w, rows.data(), sizeof(std::uint16_t) * rows.size(),
                             cudaMemcpyHostToDevice),
                  "router");
            for (const int top_k : {1, 2, 4, 6, 8}) {
                if (top_k > experts || (H != 512 && top_k != 8)) continue;
                for (int tokens = 1; tokens <= kMaxT && tokens * top_k <= kMaxA; ++tokens) {
                    for (const int scoring : {0, 1, 2}) {
                        for (const bool scaled : {false, true}) {
                            check(cudaMemset(ints, 0xff, sizeof(int) * 2 * kInts), "clear");
                            std::vector<std::uint32_t> out[2];
                            for (int arm = 0; arm < 2; ++arm) {
                                int* base = ints + arm * kInts;
                                mo::GemmArgs g;
                                g.w.codes = reinterpret_cast<const std::uint8_t*>(w);
                                g.w.k     = H;
                                g.x       = x;
                                g.ldx     = H;
                                g.tokens  = tokens;
                                g.rows    = experts;
                                g.out_f32 = logits + arm * kMaxT * kMaxE;
                                mo::SelectArgs sel;
                                sel.logits         = g.out_f32;
                                sel.experts        = experts;
                                sel.top_k          = top_k;
                                sel.tokens         = tokens;
                                sel.ids            = base;
                                sel.weights        = weights + arm * kMaxA;
                                sel.sigmoid        = scoring != 0;
                                sel.selection_bias = scoring == 1 ? bias : nullptr;
                                sel.routed_scale   = scoring == 1 ? 2.5F : 1.0F;
                                sel.expert_scale   = scaled ? scale : nullptr;
                                sel.renormalize    = scoring != 2;
                                mo::PlanArgs pl;
                                pl.ids          = base;
                                pl.assignments  = tokens * top_k;
                                pl.top_k        = top_k;
                                pl.experts      = experts;
                                pl.job_columns  = mo::kJobColumns;
                                pl.slot_of      = base + kMaxA;
                                pl.packed_token = base + 2 * kMaxA;
                                pl.job_expert   = base + 3 * kMaxA;
                                pl.job_begin    = base + 4 * kMaxA;
                                pl.job_count    = base + 5 * kMaxA;
                                pl.job_total    = base + 6 * kMaxA;
                                if (arm == 0) {
                                    mo::launch_router_simt(g, nullptr);
                                    mo::launch_select(sel, nullptr);
                                    mo::launch_plan(pl, nullptr);
                                } else {
                                    mo::launch_router_simt(g, nullptr, &sel, &pl);
                                }
                                check(cudaDeviceSynchronize(), "route");
                                const int a = tokens * top_k;
                                out[arm].resize(static_cast<std::size_t>(kInts) + a);
                                check(cudaMemcpy(out[arm].data(), base, sizeof(int) * kInts,
                                                 cudaMemcpyDeviceToHost),
                                      "copy plan");
                                check(cudaMemcpy(out[arm].data() + kInts, weights + arm * kMaxA,
                                                 sizeof(float) * a, cudaMemcpyDeviceToHost),
                                      "copy weights");
                                if (arm == 0) continue;
                                std::vector<std::uint32_t> left(static_cast<std::size_t>(tokens) *
                                                                experts);
                                check(cudaMemcpy(left.data(), g.out_f32,
                                                 sizeof(float) * left.size(),
                                                 cudaMemcpyDeviceToHost),
                                      "copy logits");
                                if (std::any_of(left.begin(), left.end(),
                                                [](std::uint32_t v) { return v != 0; })) {
                                    ++failures;
                                    std::cout << "FAIL router route E" << experts << " T" << tokens
                                              << ": a logit's word is not cleared\n";
                                }
                            }
                            if (H != 512 && tokens == 4 && scoring == 0 && !scaled) {
                                for (int t = 0; t < tokens; ++t) {
                                    std::vector<double> z(experts);
                                    for (int e = 0; e < experts; ++e) {
                                        for (int i = 0; i < H; ++i) {
                                            z[e] += from_bf16(xs[t * H + i]) *
                                                    from_bf16(rows[e * H + i]);
                                        }
                                    }
                                    std::vector<int> order(experts);
                                    std::iota(order.begin(), order.end(), 0);
                                    std::stable_sort(order.begin(), order.end(),
                                                     [&](int a, int b) { return z[a] > z[b]; });
                                    double sum = 0.0;
                                    for (int i = 0; i < top_k; ++i) sum += std::exp(z[order[i]]);
                                    for (int i = 0; i < top_k; ++i) {
                                        const int at = t * top_k + i;
                                        float score;
                                        std::memcpy(&score, &out[1][kInts + at], sizeof(score));
                                        const double want = std::exp(z[order[i]]) / sum;
                                        if (out[1][at] != static_cast<unsigned>(order[i]) ||
                                            !(std::abs(score - want) < 2e-6)) {
                                            ++failures;
                                            std::cout << "FAIL router FP64 H" << H << " E"
                                                      << experts << " token " << t << " rank " << i
                                                      << '\n';
                                        }
                                    }
                                }
                            }
                            ++cases;
                            if (out[0] != out[1]) {
                                ++failures;
                                std::cout << "FAIL router route E" << experts << " k" << top_k
                                          << " T" << tokens << " scoring " << scoring
                                          << (scaled ? " scaled" : "")
                                          << (ties == 1   ? " ties"
                                              : ties == 2 ? " ties64"
                                              : ties == 3 ? " zeros"
                                                          : "")
                                          << '\n';
                            }
                        }
                    }
                }
            }
        }
    }
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(logits),
                    static_cast<void*>(weights), static_cast<void*>(bias),
                    static_cast<void*>(scale), static_cast<void*>(ints)}) {
        check(cudaFree(p), "free");
    }
    std::cout << "router route H" << H << ": " << cases << " cases, " << failures << " failures\n";
    return failures;
}

// Keep the gate and down schedules and K order. Four sub-tiles per
// job force the generic decoder at otherwise identical geometry.
int check_iq3_block(const Case& c, std::uint32_t seed,
                    const char* schedules = "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16") {
    if (filtered_out(c.label + " full block")) return 0;
    namespace moe   = ops::detail::moe;
    const auto plan = moe::parse_plan(schedules, c.hidden).value();
    auto control    = plan;
    control.job_columns *= 4;
    const Layer l = make_layer(c, seed);
    const auto x  = random_bf16(32U * c.hidden, seed + 21, -1.0, 1.0);
    int failures  = 0;
    for (const int t : {1, 3, 8, 17, 32}) {
        const Run run    = run_op(c, l, x, 0, t, {}, &plan);
        const Run ref    = run_op(c, l, x, 0, t, {}, &control);
        const auto label = c.label + " full block T=" + std::to_string(t);
        failures += compare_run(c, l, x, {}, 0, t, run, a8_stages(c, plan), label);
        if (ref.out != run.out) {
            std::cerr << label << ": bytes differ from the four-subtile A16 plan\n";
            ++failures;
        }
    }
    return failures;
}

// A round of gpt-oss in jobs of 16 slots: MXFP4's step tile takes a job of more than eight in one
// CTA, and a token's bytes are those of jobs of eight and of the generic tile's four CTAs a job.
// The plan asks for such jobs from four slots an expert on.
int check_sixteens(const Case& c, std::uint32_t seed) {
    if (filtered_out(c.label + " sixteens")) return 0;
    namespace moe        = ops::detail::moe;
    const auto eights    = moe::parse_plan("rmma.m1.n1.w1x8|rmma.m1.n1.w1x4|a16", c.hidden).value();
    auto sixteens        = eights;
    auto generic         = eights;
    sixteens.job_columns = 16;
    generic.job_columns  = 32;
    const Layer l        = make_layer(c, seed);
    const auto x         = random_bf16(80U * c.hidden, seed + 21, -1.0, 1.0);
    const auto residual  = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    int failures         = 0;
    for (const int t : {5, 8, 31, 32, 64, 80}) {
        const auto label = c.label + " sixteens T=" + std::to_string(t);
        const Run run    = run_op(c, l, x, 0, t, residual, &sixteens);
        failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, sixteens), label);
        if (run.out != run_op(c, l, x, 0, t, residual, &eights).out ||
            run.out != run_op(c, l, x, 0, t, residual, &generic).out) {
            std::cerr << label << ": bytes differ from jobs of 8 or 32 slots\n";
            ++failures;
        }
        const auto round = moe::select_plan(l.weights, c.config, t, false);
        const bool step  = build_features().mma_bf16_native && !build_features().mma_mxf4nvf4;
        if (!round.w4a8() && round.job_columns <= 16 &&
            round.job_columns != (step && t >= 32 ? 16 : 8)) {
            std::cerr << label << ": a round's jobs have " << round.job_columns << " slots\n";
            ++failures;
        }
    }
    return failures;
}

// Each bank's refusal per stage (#311), from facts of the format alone: no weights are read, so
// the banks are descriptions at an aligned stand-in address.
// An offset window straddles the change from plane lanes to slot lanes.
// Each live plane is one chunk. Empty slots have no table entry on return.
int check_borrowed_slots() {
    namespace m     = ops::detail::moe;
    using Byte      = std::uint8_t;
    using Ptr       = const Byte*;
    constexpr int n = 268, planes = 9, stride = planes * 16;
    DeviceBuffer bank(n * stride), arena(n * stride), owners(n * sizeof(int)),
        tables(n * planes * sizeof(Ptr)), plan(ops::kMoeStagePlanBytes);
    const DeviceContext dev;
    const auto s = dev.stream;
    m::StageArgs a{};
    a.experts         = n;
    a.planes          = planes;
    a.slot_bytes      = stride;
    a.cache.slot_base = static_cast<Byte*>(arena.p);
    a.cache.slots     = n;
    a.cache.expert_of = static_cast<int*>(owners.p);
    a.plan            = plan.p;
    std::vector<int> owner(n);
    std::vector<Byte> source(bank.bytes);
    std::iota(source.begin(), source.end(), Byte{0});
    for (int i = 0; i < n; ++i) owner[i] = i % 5 == 0 ? -1 : n - 1 - i;
    check(cudaMemcpyAsync(bank.p, source.data(), bank.bytes, cudaMemcpyHostToDevice, s),
          "cache bank");
    check(cudaMemcpyAsync(owners.p, owner.data(), owners.bytes, cudaMemcpyHostToDevice, s),
          "cache owners");
    for (int q = 0; q < planes; ++q) {
        if (q % 3 == 0) a.tables[q / 3] = static_cast<Ptr*>(tables.p) + q * n;
        if (q % 3 == 1) continue;
        a.cache.bank[q]  = static_cast<Byte*>(bank.p) + 16 * q;
        a.cache.plane[q] = stride;
        a.at[q]          = 16 * q;
        a.chunks[q]      = 1;
        ++a.chunks_per_expert;
    }
    {
        constexpr int layers = ops::kMoeLoanLayers;
        DeviceBuffer targets(layers * tables.bytes);
        check(cudaMemsetAsync(targets.p, 0, targets.bytes, s), "clear loan tables");
        std::vector<Ptr> expected(layers * n * planes), actual(expected.size());
        m::LoanBatch batch{};
        for (int l = 0; l < layers; ++l) {
            auto layer      = a;
            const int count = 257 - 13 * l;
            for (int q = 0; q < planes; q += 3)
                layer.tables[q / 3] = static_cast<Ptr*>(targets.p) + (l * planes + q) * n;
            batch.layers[l] = m::loan_entry(layer, count);
            for (int i = 0; i < count; ++i) {
                if (owner[i] < 0) continue;
                for (int q = 0; q < planes; ++q)
                    if (q % 3 != 1)
                        expected[(l * planes + q) * n + owner[i]] =
                            a.cache.bank[q] + owner[i] * stride;
            }
        }
        m::launch_loan_batch(batch, layers, s);
        check(cudaMemcpyAsync(actual.data(), targets.p, targets.bytes, cudaMemcpyDeviceToHost, s),
              "read loan tables");
        check(cudaStreamSynchronize(s), "check loan prefixes");
        if (actual != expected) {
            std::cerr << "expert loan changed a different layer or slot\n";
            return 1;
        }
    }

    constexpr int first = 4;
    for (int count : {63, 64, 65, 257}) {
        check(cudaMemsetAsync(tables.p, 0, tables.bytes, s), "clear cache table");
        check(cudaMemsetAsync(arena.p, 0xcc, arena.bytes, s), "clear cache slots");
        m::launch_lend(a, first, count, s);
        std::vector<Ptr> lent(n * planes), restored(n * planes);
        std::vector<Byte> bytes(arena.bytes), want(arena.bytes, 0xcc);
        check(cudaMemcpyAsync(lent.data(), tables.p, tables.bytes, cudaMemcpyDeviceToHost, s),
              "lent slots");
        m::launch_take_back(a, first, count, 3, s);
        check(cudaMemcpyAsync(restored.data(), tables.p, tables.bytes, cudaMemcpyDeviceToHost, s),
              "returned slots");
        check(cudaMemcpyAsync(bytes.data(), arena.p, arena.bytes, cudaMemcpyDeviceToHost, s),
              "restored payload");
        check(cudaStreamSynchronize(s), "check cache");
        std::vector<Ptr> expected_lent(n * planes), expected_restored(n * planes);
        for (int i = first; i < first + count; ++i)
            for (int q = 0; q < planes; ++q) {
                if (q % 3 == 1) continue;
                const int e = owner[i], to = i * stride + 16 * q;
                std::copy_n(source.data() + std::max(e, 0) * stride + 16 * q, 16, want.data() + to);
                if (e < 0) continue;
                expected_lent[q * n + e]     = a.cache.bank[q] + e * stride;
                expected_restored[q * n + e] = a.cache.slot_base + to;
            }
        if (lent != expected_lent || restored != expected_restored || bytes != want) {
            std::cerr << "borrowed expert window of " << count
                      << " slots changed the wrong bytes\n";
            return 1;
        }
    }
    return 0;
}

// Expert relocation (MoeWeights::gate_up_experts / down_experts: the expert offload's tables).
// Every expert is copied to a shuffled place, odd ones into mapped pinned host memory, and the
// banks are zeroed; the call's bytes equal the banks' at each width, under the plan the op picks
// (R8 at decode widths, the register MMA wider) and, at the widest, the forced grouped W4A8.
// Where the ups are a bank of their own (MoeWeights::up) it moves as the other two do.
int check_relocation(const Case& base, std::uint32_t seed, const std::vector<std::int32_t>& widths,
                     const char* forced = nullptr) {
    if (filtered_out(base.label + " relocated")) return 0;
    namespace moe             = ops::detail::moe;
    Case c                    = base;
    c.expert_policy           = ops::LinearPolicy::AllowA8;
    Layer l                   = make_layer(c, seed);
    const std::size_t experts = static_cast<std::size_t>(c.experts);
    // Each expert's planes as one blob (code, high, scale, each from a 256-byte boundary) at a
    // shuffled place, odd experts in mapped host memory; the table's 3E entries per bank point at
    // the blob's planes.
    const auto align = [](std::size_t b) { return (b + 255) & ~std::size_t(255); };
    std::vector<std::size_t> place(experts);
    std::iota(place.begin(), place.end(), std::size_t{0});
    std::shuffle(place.begin(), place.end(), std::mt19937(seed));
    std::vector<void*> pinned;
    std::vector<DeviceBuffer> device;
    std::vector<std::vector<const std::uint8_t*>> table;
    std::vector<const Weight*> banks = {&l.weights.gate_up, &l.weights.down};
    if (c.up) { banks.push_back(&l.weights.up); }
    // The tables of one address: 3E entries a bank, in the order of `banks`.
    const auto point_at = [&](const void* tables) {
        const auto* t             = static_cast<const std::uint8_t* const*>(tables);
        l.weights.gate_up_experts = t;
        l.weights.down_experts    = t + 3 * experts;
        l.weights.up_experts      = c.up ? t + 6 * experts : nullptr;
    };
    const std::size_t entries = ops::kExpertPlanes * experts;
    for (const Weight* bank : banks) {
        const auto plane            = ops::moe_expert_plane_bytes(*bank, c.experts);
        const std::size_t blob      = align(plane[0]) + align(plane[1]) + plane[2];
        const std::uint8_t* base[3] = {static_cast<const std::uint8_t*>(bank->qdata),
                                       static_cast<const std::uint8_t*>(bank->qhigh),
                                       static_cast<const std::uint8_t*>(bank->scales)};
        std::vector<std::uint8_t> shared, own; // the bank's scales, and laid out expert by expert
        if (ops::moe_shares_scale_tiles(*bank, c.experts)) {
            shared.resize(ops::moe_expert_plane_bytes(*bank, 1)[2]);
            own.resize(plane[2] * experts);
            check(cudaMemcpy(shared.data(), base[2], shared.size(), cudaMemcpyDefault), "scales");
            ops::moe_own_scale_tiles(*bank, c.experts, shared.data(), own.data());
            base[2] = own.data();
        }
        const std::size_t at[3]     = {0, align(plane[0]), align(plane[0]) + align(plane[1])};
        device.emplace_back(blob * experts);
        void* host = nullptr;
        check(cudaHostAlloc(&host, blob * experts, cudaHostAllocMapped), "pinned bank");
        pinned.push_back(host);
        void* mapped = nullptr;
        check(cudaHostGetDevicePointer(&mapped, host, 0), "mapped bank");
        std::vector<const std::uint8_t*> t(3 * experts, nullptr);
        for (std::size_t e = 0; e < experts; ++e) {
            const bool on_host = (e & 1U) != 0U;
            auto* dst          = (on_host ? static_cast<std::uint8_t*>(host)
                                          : static_cast<std::uint8_t*>(device.back().p)) +
                        place[e] * blob;
            const auto* seen = (on_host ? static_cast<const std::uint8_t*>(mapped)
                                        : static_cast<const std::uint8_t*>(device.back().p)) +
                               place[e] * blob;
            for (int q = 0; q < 3; ++q) {
                if (plane[q] == 0) continue;
                check(cudaMemcpy(dst + at[q], base[q] + e * plane[q], plane[q], cudaMemcpyDefault),
                      "copy plane");
                t[static_cast<std::size_t>(q) * experts + e] = seen + at[q];
            }
        }
        table.push_back(std::move(t));
    }
    DeviceBuffer tables(entries * sizeof(void*));
    for (std::size_t b = 0; b < table.size(); ++b) {
        const std::size_t bytes = 3 * experts * sizeof(void*);
        check(cudaMemcpy(static_cast<char*>(tables.p) + b * bytes, table[b].data(), bytes,
                         cudaMemcpyHostToDevice),
              "tables");
    }
    const std::int32_t wide = widths.back();
    const auto x = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 41, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 42, -2.0, 2.0);

    struct Call {
        std::int32_t t;
        bool w4a8;          // both stages forced onto it
        bool prompt = w4a8; // under the prefill profile
    };

    std::vector<Call> calls;
    for (const std::int32_t t : widths) calls.push_back({t, false});
    const auto prompts = moe::select_plan(l.weights, c.config, wide, true);
    if (prompts.fp16_gate_up || prompts.fp16_down) calls.push_back({wide, false, true});
    // The grouped W4A8 path cannot read fragment-order IQ2_S or
    // IQ3_XXS. Test those banks on the selected R8 and RMMA paths.
    if (!c.frag_experts && (prompts.w4a8() || ops::detail::generic::w4a8_supports(c.gate_up))) {
        calls.push_back({wide, true});
    }
    const auto plan_of = [&](const Call& call) {
        if (!call.prompt && forced) return moe::parse_plan(forced, c.hidden).value();
        auto p = moe::select_plan(l.weights, c.config, call.t, call.prompt);
        if (call.w4a8) {
            p.w4a8_gate_up = p.w4a8_down = true;
            p.volta_hmma                 = false;
            p.job_columns                = moe::kJobColumns; // the tile relocated experts have
        }
        return p;
    };
    std::vector<Run> reference;
    for (const Call& call : calls) {
        const ops::ScopedPrefillRoutes profile(call.prompt);
        const auto p = plan_of(call);
        reference.push_back(run_op(c, l, x, 0, call.t, residual, &p));
    }
    // The banks no longer hold the experts: a stage that reads them shows.
    for (const Weight* bank : banks) {
        const auto plane    = ops::moe_expert_plane_bytes(*bank, 1); // all of them
        const void* base[3] = {bank->qdata, bank->qhigh, bank->scales};
        for (int q = 0; q < 3; ++q) {
            if (plane[q] != 0) {
                check(cudaMemset(const_cast<void*>(base[q]), 0, plane[q]), "zero plane");
            }
        }
    }
    point_at(tables.p);
    int failures = 0;
    for (const std::int32_t t : widths) {
        const auto p = moe::select_plan(l.weights, c.config, t, true);
        if (p.w4a8() && p.job_columns != moe::kJobColumns) {
            std::cerr << c.label << " relocated T=" << t << ": a prompt's plan has jobs of "
                      << p.job_columns << " slots\n";
            ++failures;
        }
    }
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const ops::ScopedPrefillRoutes profile(calls[i].prompt);
        const auto p  = plan_of(calls[i]);
        const Run run = run_op(c, l, x, 0, calls[i].t, residual, &p);
        if (c.frag_experts && (calls[i].t == 5 || calls[i].t == 8)) {
            const auto label = c.label + " relocated T=" + std::to_string(calls[i].t) + " (" +
                               moe::plan_name(p) + ")";
            failures += compare_run(c, l, x, residual, 0, calls[i].t, run, a8_stages(c, p), label);
        }
        if (std::memcmp(run.out.data(), reference[i].out.data(), run.out.size() * 2) != 0) {
            std::cerr << c.label << " relocated T=" << calls[i].t << (calls[i].w4a8 ? " W4A8" : "")
                      << ": bytes differ from the banks'\n";
            ++failures;
        }
    }
    // The same calls with the misses staged (MoeWeights::staging): the experts in device memory
    // count as held (their gate/up buffer is the "arena"), the host ones are copied first.
    const ops::MoeExpertSlot expert_slot = ops::moe_expert_slot(l.weights, c.experts);
    const std::size_t slot_bytes         = expert_slot.bytes;
    DeviceBuffer staging(64 * slot_bytes);
    DeviceBuffer call_tables(entries * sizeof(void*));
    DeviceBuffer stage_plan(ops::kMoeStagePlanBytes);
    l.weights.held_begin    = static_cast<const std::uint8_t*>(device[0].p);
    l.weights.held_end      = static_cast<const std::uint8_t*>(device[0].p) + device[0].bytes;
    l.weights.staging       = static_cast<std::uint8_t*>(staging.p);
    l.weights.staging_bytes = staging.bytes;
    l.weights.call_tables   = static_cast<const std::uint8_t**>(call_tables.p);
    l.weights.stage_plan    = stage_plan.p;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const ops::ScopedPrefillRoutes profile(calls[i].prompt);
        const auto p  = plan_of(calls[i]);
        const Run run = run_op(c, l, x, 0, calls[i].t, residual, &p);
        if (std::memcmp(run.out.data(), reference[i].out.data(), run.out.size() * 2) != 0) {
            std::cerr << c.label << " staged T=" << calls[i].t << (calls[i].w4a8 ? " W4A8" : "")
                      << ": bytes differ from the banks'\n";
            ++failures;
        }
    }
    // A prompt call past kMoeOffloadTile of offloaded experts (MoeWeights::offloaded): one routing
    // and one staging, the experts tile by tile. The bytes of the whole call, in less workspace.
    const std::int32_t many = ops::kMoeOffloadTile + 901;
    const auto x_many =
        random_bf16(static_cast<std::size_t>(many) * c.hidden, seed + 43, -1.0, 1.0);
    const auto residual_many = random_bf16(x_many.size(), seed + 44, -2.0, 2.0);
    std::vector<std::uint16_t> whole;
    const auto tiled = [&](Layer& layer, const char* what) {
        const ops::ScopedPrefillRoutes profile(true);
        std::size_t capacity = 0;
        if (whole.empty()) {
            const Run run = run_op(c, layer, x_many, 0, many, residual_many);
            whole         = run.out;
            capacity      = run.capacity;
        }
        layer.weights.offloaded = true;
        const Run run           = run_op(c, layer, x_many, 0, many, residual_many);
        layer.weights.offloaded = false;
        if (run.out != whole || run.peak > run.capacity ||
            (capacity != 0 && run.capacity >= capacity)) {
            std::cerr << c.label << " tiled T=" << many << " (" << what << "): "
                      << (run.out != whole ? "bytes differ from the whole call's"
                                           : "its workspace is not a tile's")
                      << ", " << run.peak << " of " << run.capacity << " bytes\n";
            ++failures;
        }
    };
    tiled(l, "staged");
    // The device-side cache (MoeDeviceCache): banks contiguous in
    // mapped host memory, 12 slots; every call twice, the second finding experts the first
    // admitted. The slots and the tables must agree afterwards.
    {
        const int slots = 12;
        DeviceBuffer arena(static_cast<std::size_t>(slots) * slot_bytes);
        std::vector<int> init_slot(experts, -1), init_expert(slots, -1);
        DeviceBuffer slot_of(experts * sizeof(int)), expert_of(slots * sizeof(int)),
            heat(experts * sizeof(float)), routed(sizeof(int)),
            stats(8 * sizeof(unsigned long long)); // admitting calls, then wider ones
        slot_of.copy_from_host(init_slot.data(), slot_of.bytes);
        expert_of.copy_from_host(init_expert.data(), expert_of.bytes);
        check(cudaMemset(heat.p, 0, heat.bytes), "heat");
        check(cudaMemset(routed.p, 0, routed.bytes), "routed");
        check(cudaMemset(stats.p, 0, stats.bytes), "stats");
        ops::MoeDeviceCache dc;
        dc.slot_of    = static_cast<int*>(slot_of.p);
        dc.expert_of  = static_cast<int*>(expert_of.p);
        dc.heat       = static_cast<float*>(heat.p);
        dc.routed     = static_cast<int*>(routed.p);
        dc.slots      = slots;
        dc.slot_base  = static_cast<std::uint8_t*>(arena.p);
        dc.slot_bytes = slot_bytes;
        std::vector<const std::uint8_t*> contiguous(entries, nullptr);
        int b = 0;
        for (const Weight* bank : banks) {
            const auto plane = ops::moe_expert_plane_bytes(*bank, c.experts);
            for (int q = 0; q < 3; ++q) {
                dc.plane[3 * b + q] = plane[static_cast<std::size_t>(q)];
                if (plane[static_cast<std::size_t>(q)] == 0) continue;
                void* host = nullptr;
                check(cudaHostAlloc(&host, plane[static_cast<std::size_t>(q)] * experts,
                                    cudaHostAllocMapped),
                      "contiguous bank");
                pinned.push_back(host);
                void* mapped = nullptr;
                check(cudaHostGetDevicePointer(&mapped, host, 0), "mapped contiguous");
                dc.bank[3 * b + q] = static_cast<const std::uint8_t*>(mapped);
                for (std::size_t e = 0; e < experts; ++e) {
                    auto* at =
                        static_cast<std::uint8_t*>(mapped) + e * plane[static_cast<std::size_t>(q)];
                    check(cudaMemcpy(at,
                                     table[static_cast<std::size_t>(b)]
                                          [static_cast<std::size_t>(q) * experts + e],
                                     plane[static_cast<std::size_t>(q)], cudaMemcpyDefault),
                          "contiguous plane");
                    contiguous[static_cast<std::size_t>(3 * b + q) * experts + e] = at;
                }
            }
            ++b;
        }
        DeviceBuffer clock_tables(entries * sizeof(void*));
        // contiguous is [bank][plane][expert] already.
        clock_tables.copy_from_host(contiguous.data(), clock_tables.bytes);
        point_at(clock_tables.p);
        l.weights.held_begin   = static_cast<const std::uint8_t*>(arena.p);
        l.weights.held_end     = static_cast<const std::uint8_t*>(arena.p) + arena.bytes;
        l.weights.device_cache = &dc;
        l.weights.stage_stats  = static_cast<unsigned long long*>(stats.p);
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 0; i < calls.size(); ++i) {
                const ops::ScopedPrefillRoutes profile(calls[i].prompt);
                const auto p  = plan_of(calls[i]);
                const Run run = run_op(c, l, x, 0, calls[i].t, residual, &p);
                if (std::memcmp(run.out.data(), reference[i].out.data(), run.out.size() * 2) != 0) {
                    std::cerr << c.label << " device cache pass " << pass << " T=" << calls[i].t
                              << (calls[i].w4a8 ? " W4A8" : "")
                              << ": bytes differ from the banks'\n";
                    ++failures;
                }
            }
        }
        // Prestaging (MoePrestage, #1578): two layers on these banks; the first's wide call ends by
        // copying the second's misses into the staging on a side stream, and the second's call
        // reads them from there. The second's bytes equal the banks'.
        {
            DeviceBuffer maps(experts * sizeof(int)), plan_scratch(ops::kMoeStagePlanBytes);
            ops::MoePrestage pre;
            pre.bank       = static_cast<std::uint8_t*>(staging.p);
            pre.slots      = static_cast<int>(staging.bytes / slot_bytes);
            pre.slot_bytes = slot_bytes;
            pre.slot_of    = static_cast<int*>(maps.p);
            pre.plan       = plan_scratch.p;
            check(cudaEventCreateWithFlags(&pre.fork, cudaEventDisableTiming), "fork");
            check(cudaEventCreateWithFlags(&pre.join, cudaEventDisableTiming), "join");
            check(cudaStreamCreateWithFlags(&pre.stream, cudaStreamNonBlocking), "copy stream");
            pre.min_assignments_per_expert = 0; // every width prestages here
            // A second layer of the same banks (run_op reads only the weights and the flags).
            Layer second              = make_layer(c, seed);
            second.weights            = l.weights;
            second.has_router_bias    = l.has_router_bias;
            second.has_selection_bias = l.has_selection_bias;
            second.has_expert_scale   = l.has_expert_scale;
            second.has_expert_bias    = l.has_expert_bias;
            second.has_shared         = l.has_shared;
            second.has_shared_gate    = l.has_shared_gate;
            second.weights.prestage   = &pre;
            l.weights.prestage        = &pre;
            l.weights.prestage_next   = &second.weights;
            const Call call{wide, false};
            const ops::ScopedPrefillRoutes profile(false);
            const auto p     = plan_of(call);
            std::size_t want = 0;
            for (std::size_t i = 0; i < calls.size(); ++i) {
                if (calls[i].t == wide && !calls[i].prompt) want = i;
            }
            // The kernel warm-up records the first's call, and a prompt's chunk may end there: the
            // recording ends all the same, twice, and the second's call takes none of its copies.
            {
                const std::size_t bytes = static_cast<std::size_t>(wide) * c.hidden * 2;
                DeviceBuffer in(bytes), out(bytes);
                DeviceArena workspace(std::max<std::size_t>(
                    ops::moe_workspace_bytes(l.weights, c.config, wide, wide), 256));
                const Tensor tx(in.p, DType::BF16, {c.hidden, wide});
                Tensor tout(out.p, DType::BF16, {c.hidden, wide});
                const DeviceContext device;
                for (int time = 0; time < 2; ++time) {
                    KernelRecording recording(device);
                    ops::detail::moe::moe_with_plan(tx, l.weights, c.config, c.epilogue, tout,
                                                    workspace, device.stream, p);
                    RecordedKernels found;
                    recording.finish(found);
                }
                check(cudaMemset(staging.p, 0xff, staging.bytes), "nothing copied");
                const Run run = run_op(c, second, x, 0, call.t, residual, &p);
                if (std::memcmp(run.out.data(), reference[want].out.data(), run.out.size() * 2) !=
                    0) {
                    std::cerr << c.label << " after a recording T=" << wide
                              << ": bytes differ from the banks'\n";
                    ++failures;
                }
            }
            (void)run_op(c, l, x, 0, call.t, residual, &p);
            const bool queued = pre.pending == &second.weights;
            const Run run     = run_op(c, second, x, 0, call.t, residual, &p);
            if (!queued || pre.pending != nullptr ||
                std::memcmp(run.out.data(), reference[want].out.data(), run.out.size() * 2) != 0) {
                std::cerr << c.label << " prestaged T=" << wide
                          << (queued ? ": bytes differ from the banks'\n"
                                     : ": the first layer queued no copies\n");
                ++failures;
            }
            tiled(l, "starts the next layer's copies");
            if (pre.pending != &second.weights) {
                std::cerr << c.label << " tiled: the first layer queued no copies\n";
                ++failures;
            }
            tiled(second, "prestaged");
            l.weights.prestage      = nullptr;
            l.weights.prestage_next = nullptr;
            check(cudaStreamSynchronize(pre.stream), "copy stream");
            (void)cudaEventDestroy(pre.fork);
            (void)cudaEventDestroy(pre.join);
            (void)cudaStreamDestroy(pre.stream);
        }
        // Five slots lent to other work (moe_lend, #2335), which writes over them: a prompt's call
        // reads their experts from the banks. Taken back, the slots hold them again: the calls and
        // the tables below find them as they were.
        {
            const int lent = 5;
            ops::moe_lend(l.weights, 0, lent, nullptr);
            check(cudaMemset(arena.p, 0xcc, lent * slot_bytes), "written over");
            tiled(l, "five slots lent");
            // Nor does a short call between the wide ones take them: it admits nothing.
            dc.lent = true;
            for (std::size_t i = 0; i < calls.size(); ++i) {
                const ops::ScopedPrefillRoutes profile(calls[i].prompt);
                const auto p  = plan_of(calls[i]);
                const Run run = run_op(c, l, x, 0, calls[i].t, residual, &p);
                if (std::memcmp(run.out.data(), reference[i].out.data(), run.out.size() * 2) != 0) {
                    std::cerr << c.label << " beside lent slots T=" << calls[i].t
                              << ": bytes differ from the banks'\n";
                    ++failures;
                }
            }
            dc.lent = false;
            std::vector<unsigned char> held(lent * slot_bytes);
            check(cudaMemcpy(held.data(), arena.p, held.size(), cudaMemcpyDeviceToHost), "lent");
            if (std::ranges::count(held, 0xcc) != static_cast<std::ptrdiff_t>(held.size())) {
                std::cerr << c.label << ": a call wrote into lent slots\n";
                ++failures;
            }
            ops::moe_take_back(l.weights, 0, lent, nullptr);
            tiled(l, "taken back");
        }
        // The narrowest call twice more: the second copies nothing (its experts were admitted).
        std::vector<unsigned long long> start(8), before(8), after(8);
        {
            const ops::ScopedPrefillRoutes profile(false);
            const Call one{widths.front(), false};
            const auto p = plan_of(one);
            check(cudaMemcpy(start.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost), "stats");
            (void)run_op(c, l, x, 0, one.t, residual, &p);
            check(cudaMemcpy(before.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost), "stats");
            (void)run_op(c, l, x, 0, one.t, residual, &p);
            check(cudaMemcpy(after.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost), "stats");
        }
        if (after[2] != before[2] || after[1] == before[1]) {
            std::cerr << c.label << " device cache: a repeated call copied " << after[2] - before[2]
                      << " experts (want 0 of " << after[1] - before[1] << ")\n";
            ++failures;
        }
        // A call that finds all its experts held has a plan of its own (stage_held): the same
        // count.
        if (after[1] - before[1] != before[1] - start[1]) {
            std::cerr << c.label << " device cache: a repeated call counted "
                      << after[1] - before[1] << " experts, the call " << before[1] - start[1]
                      << "\n";
            ++failures;
        }
        // An admitting call counts in words 0-3, never in a wider call's 4-7.
        if (after[0] != before[0] + 1 || after[4] != before[4] || after[5] != before[5]) {
            std::cerr << c.label << " device cache: a narrow call counted as "
                      << after[0] - before[0] << " admitting and " << after[4] - before[4]
                      << " wider calls (want 1, 0)\n";
            ++failures;
        }
        // A round of a decode admits at any width, a prompt's wide call does not.
        if (const std::int32_t t = calls.back().t; t * c.config.top_k > dc.admit_assignments) {
            for (const bool prompt : {false, true}) {
                before = after;
                const ops::ScopedPrefillRoutes profile(prompt);
                const auto p = plan_of({t, false});
                (void)run_op(c, l, x, 0, t, residual, &p);
                check(cudaMemcpy(after.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost),
                      "stats");
                if (after[0] != before[0] + (prompt ? 0 : 1) ||
                    after[4] != before[4] + (prompt ? 1 : 0)) {
                    std::cerr << c.label
                              << " device cache: " << (prompt ? "a prompt's" : "a round's")
                              << " call of " << t << " rows counted as " << after[0] - before[0]
                              << " admitting and " << after[4] - before[4] << " wider calls\n";
                    ++failures;
                }
            }
        }
        std::vector<int> got_slot(experts), got_expert(slots);
        std::vector<unsigned long long> got_stats(8);
        check(cudaMemcpy(got_slot.data(), slot_of.p, slot_of.bytes, cudaMemcpyDeviceToHost),
              "slot_of");
        check(cudaMemcpy(got_expert.data(), expert_of.p, expert_of.bytes, cudaMemcpyDeviceToHost),
              "expert_of");
        check(cudaMemcpy(got_stats.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost), "stats");
        std::vector<const std::uint8_t*> got_tables(entries);
        check(cudaMemcpy(got_tables.data(), clock_tables.p, clock_tables.bytes,
                         cudaMemcpyDeviceToHost),
              "clock tables");
        int held = 0;
        for (int sl = 0; sl < slots; ++sl) {
            const int e = got_expert[static_cast<std::size_t>(sl)];
            if (e < 0) continue;
            ++held;
            const auto* want = static_cast<const std::uint8_t*>(arena.p) +
                               static_cast<std::size_t>(sl) * slot_bytes;
            if (got_slot[static_cast<std::size_t>(e)] != sl ||
                got_tables[static_cast<std::size_t>(e)] != want) {
                std::cerr << c.label << " device cache: slot " << sl << " and expert " << e
                          << " disagree\n";
                ++failures;
            }
        }
        for (std::size_t e = 0; e < experts; ++e) {
            if (got_slot[e] < 0 && got_tables[e] != contiguous[e]) {
                std::cerr << c.label << " device cache: expert " << e
                          << " is not held but its entry is not the bank's\n";
                ++failures;
            }
        }
        const unsigned long long distinct = got_stats[1], copied = got_stats[2];
        if (held != slots || copied == 0) {
            std::cerr << c.label << " device cache: " << held << " slots used, " << copied << " of "
                      << distinct << " experts copied (want every slot used and hits)\n";
            ++failures;
        }
        l.weights.device_cache = nullptr;
        l.weights.stage_stats  = nullptr;
    }
    // A file-resident layer (#1574): no bank in memory, the tables point at nothing it does not
    // hold; every miss goes through the fetch mailbox, answered here by a host thread copying the
    // expert's planes from a host copy into the bounce slot of its copy index (the readers'
    // protocol without the file). A cache of 12 slots; every call twice.
    {
        const int slots = 12;
        const auto& slot_at     = expert_slot.at;
        const auto& plane_bytes = expert_slot.plane;
        std::array<std::vector<std::uint8_t>, ops::kExpertPlanes> host_plane;
        {
            for (std::size_t q = 0; q < plane_bytes.size(); ++q) {
                const std::size_t bytes = plane_bytes[q];
                host_plane[q].resize(bytes * experts);
                for (std::size_t e = 0; bytes != 0 && e < experts; ++e) {
                    check(cudaMemcpy(host_plane[q].data() + e * bytes,
                                     table[q / 3][(q % 3) * experts + e], bytes, cudaMemcpyDefault),
                          "host plane");
                }
            }
        }
        DeviceBuffer arena(static_cast<std::size_t>(slots) * slot_bytes);
        DeviceBuffer all_staging(experts * slot_bytes);
        std::vector<int> init_slot(experts, -1), init_expert(slots, -1);
        DeviceBuffer slot_of(experts * sizeof(int)), expert_of(slots * sizeof(int)),
            heat(experts * sizeof(float)), routed(sizeof(int)), fetch_state(2 * sizeof(unsigned));
        slot_of.copy_from_host(init_slot.data(), slot_of.bytes);
        expert_of.copy_from_host(init_expert.data(), expert_of.bytes);
        check(cudaMemset(heat.p, 0, heat.bytes), "heat");
        check(cudaMemset(routed.p, 0, routed.bytes), "routed");
        check(cudaMemset(fetch_state.p, 0, fetch_state.bytes), "fetch state");
        ops::MoeDeviceCache dc;
        dc.slot_of    = static_cast<int*>(slot_of.p);
        dc.expert_of  = static_cast<int*>(expert_of.p);
        dc.heat       = static_cast<float*>(heat.p);
        dc.routed     = static_cast<int*>(routed.p);
        dc.slots      = slots;
        dc.slot_base  = static_cast<std::uint8_t*>(arena.p);
        dc.slot_bytes = slot_bytes;
        std::ranges::copy(plane_bytes, dc.plane); // banks: none
        DeviceBuffer empty_tables(entries * sizeof(void*));
        check(cudaMemset(empty_tables.p, 0, empty_tables.bytes), "empty tables");
        void* box_host = nullptr;
        check(cudaHostAlloc(&box_host, sizeof(ops::host_moe::FetchBox), cudaHostAllocMapped),
              "fetch box");
        std::memset(box_host, 0, sizeof(ops::host_moe::FetchBox));
        void* box_dev = nullptr;
        check(cudaHostGetDevicePointer(&box_dev, box_host, 0), "mapped box");
        void* bounce_host = nullptr;
        check(cudaHostAlloc(&bounce_host, experts * slot_bytes, cudaHostAllocMapped), "bounce");
        void* bounce_dev = nullptr;
        check(cudaHostGetDevicePointer(&bounce_dev, bounce_host, 0), "mapped bounce");
        auto* box = static_cast<ops::host_moe::FetchBox*>(box_host);
        std::atomic<bool> stop{false};
        std::atomic<int> fetched{0};
        std::thread reader([&] {
            std::uint32_t last = 0;
            while (!stop.load()) {
                const std::uint32_t seq = box->seq;
                if (seq == last) {
                    std::this_thread::yield();
                    continue;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                last = seq;
                for (int i = 0; i < box->count; ++i) {
                    const auto e = static_cast<std::size_t>(box->expert[i]);
                    auto* slot   = static_cast<std::uint8_t*>(bounce_host) +
                                 static_cast<std::size_t>(i) * slot_bytes;
                    for (std::size_t q = 0; q < plane_bytes.size(); ++q) {
                        if (plane_bytes[q] == 0) continue;
                        std::memcpy(slot + slot_at[q], host_plane[q].data() + e * plane_bytes[q],
                                    plane_bytes[q]);
                    }
                    fetched.fetch_add(1);
                }
                std::atomic_thread_fence(std::memory_order_release);
                box->done = seq;
            }
        });
        point_at(empty_tables.p);
        l.weights.held_begin    = static_cast<const std::uint8_t*>(arena.p);
        l.weights.held_end      = static_cast<const std::uint8_t*>(arena.p) + arena.bytes;
        l.weights.staging       = static_cast<std::uint8_t*>(all_staging.p);
        l.weights.staging_bytes = all_staging.bytes;
        l.weights.device_cache  = &dc;
        l.weights.fetch_box     = box_dev;
        l.weights.fetch_bounce  = static_cast<const std::uint8_t*>(bounce_dev);
        l.weights.fetch_state   = static_cast<unsigned*>(fetch_state.p);
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 0; i < calls.size(); ++i) {
                const ops::ScopedPrefillRoutes profile(calls[i].prompt);
                const auto p  = plan_of(calls[i]);
                const Run run = run_op(c, l, x, 0, calls[i].t, residual, &p);
                if (std::memcmp(run.out.data(), reference[i].out.data(), run.out.size() * 2) != 0) {
                    std::cerr << c.label << " file-resident pass " << pass << " T=" << calls[i].t
                              << (calls[i].w4a8 ? " W4A8" : "")
                              << ": bytes differ from the banks'\n";
                    ++failures;
                }
            }
        }
        stop.store(true);
        reader.join();
        if (fetched.load() == 0) {
            std::cerr << c.label << " file-resident: nothing was fetched\n";
            ++failures;
        }
        l.weights.device_cache = nullptr;
        l.weights.fetch_box    = nullptr;
        l.weights.fetch_bounce = nullptr;
        l.weights.fetch_state  = nullptr;
        cudaFreeHost(bounce_host);
        cudaFreeHost(box_host);
    }
    for (void* h : pinned) cudaFreeHost(h);
    if (failures == 0) {
        std::cout << c.label
                  << ": relocated, staged, clock-cached and file-fetched experts (device and "
                     "mapped host) equal the banks at "
                  << calls.size() << " calls\n";
    }
    return failures;
}

// A weight's descriptor over an address nothing reads.
Weight stand_in_weight(QType q, std::int32_t n, std::int32_t k) {
    void* const payload = reinterpret_cast<void*>(std::uintptr_t{1} << 32);
    if (q == QType::BF16) {
        Weight w;
        w.qtype  = q;
        w.layout = QuantLayout::Contiguous;
        w.qdata = w.payload = payload;
        w.payload_bytes     = static_cast<std::size_t>(n) * k * 2;
        w.n = w.shape[0] = w.padded_shape[0] = n;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim                               = 2;
        return w;
    }
    qw::PatternedWeightOptions options;
    options.descriptor_only = true;
    return qw::make_patterned_weight(q, n, k, 7U, options).device_weight(payload);
}

// Compare the mailbox selection and ordered entries against a stable CPU sort.
// The last few experts can fit even after a larger one exceeded the budget.
int check_cpu_priority() {
    namespace m     = ops::detail::moe;
    using Header    = ops::host_moe::Mailbox;
    using Byte      = std::uint8_t;
    using Ptr       = const Byte*;
    constexpr int n = 64, top = 8, tokens = 16, total = top * tokens, hidden = 256;
    DeviceContext dev;
    const auto s = dev.stream;
    DeviceBuffer input(tokens * hidden * 2), state(8), indices(total * 4), weights(total * 4),
        in(n * 6 * sizeof(Ptr)), out(in.bytes), zero(16), plan(ops::kMoeStagePlanBytes);
    PinnedHostBuffer mailbox(sizeof(Header) + input.bytes);
    m::StageArgs a{};
    a.plan          = plan.p;
    a.mailbox       = mailbox.device();
    a.x_offset      = sizeof(Header);
    a.experts       = n;
    a.tokens        = tokens;
    a.top_k         = top;
    a.hidden        = hidden;
    a.assignments   = total;
    a.planes        = 6;
    a.pcie_share256 = 64;
    a.x             = static_cast<std::uint16_t*>(input.p);
    a.state         = static_cast<unsigned*>(state.p);
    a.ids           = static_cast<int*>(indices.p);
    a.weights       = static_cast<float*>(weights.p);
    a.zero          = static_cast<Byte*>(zero.p);
    a.arena_begin   = a.zero;
    a.arena_end     = a.zero + 16;
    std::vector<Ptr> base(n * 6, static_cast<Byte*>(input.p));
    for (int q = 0; q < 2; ++q) {
        a.tables[q] = static_cast<Ptr*>(in.p) + 3 * q * n;
        a.out[q]    = static_cast<Ptr*>(out.p) + 3 * q * n;
    }
    std::vector<float> logits(total);
    std::iota(logits.begin(), logits.end(), 0.f);
    check(cudaMemcpyAsync(in.p, base.data(), in.bytes, cudaMemcpyHostToDevice, s), "bank");
    check(cudaMemcpyAsync(weights.p, logits.data(), weights.bytes, cudaMemcpyHostToDevice, s),
          "weights");
    check(cudaMemsetAsync(input.p, 0, input.bytes, s), "activations");
    for (int distinct : {15, 16, 17, 37, 48, 63}) {
        std::vector<int> ids(total), count(distinct), order(distinct);
        for (int i = 0; i < total; ++i) {
            ids[i] = (i + 3) % distinct;
            ++count[ids[i]];
        }
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int i, int j) { return count[i] > count[j]; });
        int slots = 0;
        std::vector<bool> cpu(distinct);
        for (int j = distinct / 4; j < distinct; ++j) {
            int e = order[j];
            if (slots + count[e] > ops::host_moe::kMaxEntries) continue;
            slots += count[e];
            cpu[e] = true;
        }
        check(cudaMemsetAsync(state.p, 0, state.bytes, s), "state");
        check(cudaMemcpyAsync(indices.p, ids.data(), indices.bytes, cudaMemcpyHostToDevice, s),
              "experts");
        m::launch_stage(a, 2, false, s);
        check(cudaStreamSynchronize(s), "mailbox priority");
        const auto* box = static_cast<const Header*>(mailbox.data());
        if (box->entries != slots || box->seq != 1) return 1;
        int j = 0;
        for (int i = 0; i < total; ++i)
            if (cpu[ids[i]]) {
                if (box->expert[j] != ids[i] || box->token[j] != i / top ||
                    box->weight[j] != logits[i]) {
                    std::cerr << "CPU priority mismatch with " << distinct << " misses\n";
                    return 1;
                }
                ++j;
            }
    }
    return 0;
}

// Where a prompt's shared expert runs under the invariant profile (shared_in_ring_passes): behind
// the experts if a matrix of its gate and up is one of the exact ring's, whichever of the two holds
// it where they have two formats.
int check_shared_order() {
    if (filtering()) return 0;
    const auto matrix = [](QType q, std::int32_t n) { return stand_in_weight(q, n, 2048); };
    int failures      = 0;
    const auto is     = [&](const char* what, const ops::MoeWeights& w, std::int32_t tokens,
                        bool want) {
        if (ops::detail::moe::shared_in_ring_passes(w, tokens) != want) {
            std::cerr << "shared expert, " << what << ", " << tokens << " tokens: expected "
                      << (want ? "behind the experts" : "beside them") << '\n';
            ++failures;
        }
    };
    ops::MoeWeights one, gate, up, none;
    one.shared_gate_up  = matrix(QType::GGML_Q6_K, 1024);
    gate.shared_gate_up = matrix(QType::GGML_Q6_K, 512);
    gate.shared_up      = matrix(QType::BF16, 512);
    up.shared_gate_up   = matrix(QType::BF16, 512);
    up.shared_up        = matrix(QType::GGML_Q6_K, 512);
    none.shared_gate_up = matrix(QType::BF16, 512);
    none.shared_up      = matrix(QType::BF16, 512);
    is("fast", one, 1024, false);
    const ops::ScopedInvariantRoutes invariant(true);
    const bool ring = ops::detail::generic::ring_on_device();
    is("one matrix", one, 1024, ring);
    is("one matrix", one, 8, false);
    is("the gate on the ring", gate, 1024, ring);
    is("the up on the ring", up, 1024, ring);
    is("neither on the ring", none, 1024, false);
    return failures;
}

// Exercise both complete packets and the scalar fallback with a real mapped
// CPU mailbox. Reserve a page for its header, no worker needs to be running.
int check_cpu_activations() {
    namespace m     = ops::detail::moe;
    using Byte      = std::uint8_t;
    using Ptr       = const Byte*;
    constexpr int n = 8, tokens = 3, top = 4, assignments = top * tokens;
    DeviceContext dev;
    const auto s = dev.stream;
    DeviceBuffer indices(assignments * 4), weights(assignments * 4), state(8), zero(16),
        in(n * 6 * sizeof(Ptr)), out(in.bytes), plan(ops::kMoeStagePlanBytes);
    m::StageArgs a{};
    a.plan          = plan.p;
    a.experts       = n;
    a.planes        = 6;
    a.state         = static_cast<unsigned*>(state.p);
    a.zero          = static_cast<Byte*>(zero.p);
    a.arena_begin   = a.zero;
    a.arena_end     = a.zero + 16;
    a.assignments   = assignments;
    a.top_k         = top;
    a.tokens        = tokens;
    a.pcie_share256 = 0;
    a.ids           = static_cast<int*>(indices.p);
    a.weights       = static_cast<float*>(weights.p);
    std::vector<int> ids(assignments);
    for (int i = 0; i < assignments; ++i) ids[i] = i % n;
    std::vector<Ptr> bank(n * 6, static_cast<Byte*>(indices.p));
    for (int q = 0; q < 2; ++q) {
        a.tables[q] = static_cast<Ptr*>(in.p) + 3 * q * n;
        a.out[q]    = static_cast<Ptr*>(out.p) + 3 * q * n;
    }
    check(cudaMemcpyAsync(indices.p, ids.data(), indices.bytes, cudaMemcpyHostToDevice, s),
          "indices");
    check(cudaMemcpyAsync(in.p, bank.data(), in.bytes, cudaMemcpyHostToDevice, s), "tables");
    check(cudaMemsetAsync(weights.p, 0, weights.bytes, s), "weights");
    for (int hidden : {1024, 1027})
        for (int shift : {0, 1, 2}) {
            a.hidden   = hidden;
            a.x_offset = 4096 + (shift == 1 ? 2 : 0);
            std::vector<std::uint16_t> x(tokens * hidden);
            std::iota(x.begin(), x.end(), std::uint16_t{177});
            DeviceBuffer input(2 * x.size() + 16);
            auto* start = static_cast<std::uint16_t*>(input.p) + (shift == 2 ? 1 : 0);
            a.x         = start;
            PinnedHostBuffer mailbox(a.x_offset + 2 * x.size() + 16);
            auto* begin = static_cast<Byte*>(mailbox.data()) + a.x_offset;
            std::memset(mailbox.data(), 0x41, mailbox.size());
            a.mailbox = mailbox.device();
            check(cudaMemsetAsync(state.p, 0, state.bytes, s), "state");
            check(cudaMemcpyAsync(start, x.data(), 2 * x.size(), cudaMemcpyHostToDevice, s),
                  "input");
            m::launch_stage(a, 2, false, s);
            check(cudaStreamSynchronize(s), "mailbox activation");
            if (begin[-1] != 0x41 || begin[2 * x.size()] != 0x41 ||
                std::memcmp(begin, x.data(), 2 * x.size())) {
                std::cerr << "CPU mailbox activation mismatch with width " << hidden << '\n';
                return 1;
            }
        }
    return 0;
}

int check_bank_refusals() {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    using R       = moe::BankRefusal;
    alignas(16) static const std::uint8_t stand_in[32] = {};
    const auto bank = [](QType q, std::int32_t k, QuantLayout layout) {
        Weight w;
        w.qtype  = q;
        w.n      = 256;
        w.k      = k;
        w.layout = layout;
        w.qdata  = stand_in;
        return w;
    };
    int failures   = 0;
    const auto is  = [&](const char* what, R got, R want) {
        if (got != want) {
            std::cerr << "bank refusals " << what << ": " << moe::bank_refusal_name(got)
                      << ", expected " << moe::bank_refusal_name(want) << '\n';
            ++failures;
        }
    };
    const Weight q4k = bank(QType::GGML_Q4_K, 2048, QuantLayout::GgmlBlocks);
    is("Q4_K R8", moe::r8_bank_refusal(q4k), R::None);
    is("Q4_K frag R8", moe::r8_bank_refusal(bank(QType::GGML_Q4_K, 2048, QuantLayout::GgmlFrag)),
       R::None);
    is("Q6_K frag R8", moe::r8_bank_refusal(bank(QType::GGML_Q6_K, 2048, QuantLayout::GgmlFrag)),
       R::FragCodec);
    is("IQ3_S frag R8", moe::r8_bank_refusal(bank(QType::GGML_IQ3_S, 2048, QuantLayout::GgmlFrag)),
       R::FragCodec);
    is("BF16 R8", moe::r8_bank_refusal(bank(QType::BF16, 2048, QuantLayout::RowSplit)), R::Format);
    Weight permuted = bank(QType::U4_G128_ZP_FP16, 2048, QuantLayout::RowGroupZp);
    permuted.k_order = stand_in;
    is("ordered U4 R8", moe::r8_bank_refusal(permuted), R::KOrder);
    // Q4_K reads 64 values a load: K 2048 + 32 is not whole loads.
    is("Q4_K K 2080 R8", moe::r8_bank_refusal(bank(QType::GGML_Q4_K, 2080, QuantLayout::GgmlBlocks)),
       R::KGroup);
    Weight shifted = q4k;
    shifted.qdata  = stand_in + 8;
    is("Q4_K at +8 bytes R8", moe::r8_bank_refusal(shifted), R::Alignment);
    is("NVFP4 R8", moe::r8_bank_refusal(bank(QType::NVFP4, 2048, QuantLayout::RowSplit)),
       ops::detail::kNativeNvfp4 ? R::NativeBuild : R::None);
    // r8_expert_supports is the refusal's None, format by format.
    for (const QType q : {QType::GGML_Q4_K, QType::GGML_Q6_K, QType::GGML_Q4_0, QType::GGML_IQ2_S,
                          QType::MXFP4, QType::NVFP4, QType::BF16, QType::Q4_G64_FP16}) {
        for (const QuantLayout at : {QuantLayout::RowSplit, QuantLayout::GgmlFrag}) {
            const Weight w = bank(q, 4096, at);
            if (moe::r8_expert_supports(w) != (moe::r8_bank_refusal(w) == R::None)) {
                std::cerr << "bank refusals: r8_expert_supports disagrees on " << qname(q) << '\n';
                ++failures;
            }
        }
    }

    ops::MoeWeights layer;
    layer.expert_policy = ops::LinearPolicy::AllowA8;
    is("Q4_K W4A8", moe::w4a8_bank_refusal(layer, q4k), R::None);
    is("BF16 W4A8", moe::w4a8_bank_refusal(layer, bank(QType::BF16, 2048, QuantLayout::RowSplit)),
       R::Format);
    is("Q4_0 K 48 W4A8", moe::w4a8_bank_refusal(layer, bank(QType::GGML_Q4_0, 48, QuantLayout::GgmlPlanes)),
       R::KGroup);
    layer.expert_policy = ops::LinearPolicy::A16Only;
    is("Q4_K W4A8 under A16Only", moe::w4a8_bank_refusal(layer, q4k), R::Policy);
    // with_w4a8 (#311): each stage where its own bank is admitted; an NVFP4 bank refused for the
    // A4 policy (the builds with the W4A4 kernels) keeps the Q4_K stage off the tier too.
    {
        ops::MoeWeights mix;
        mix.expert_policy = ops::LinearPolicy::AllowA8;
        mix.gate_up       = q4k;
        mix.down          = bank(QType::GGML_IQ3_XXS, 2048, QuantLayout::GgmlFrag);
        const auto half   = moe::with_w4a8(moe::MoePlan{}, mix, true);
        const auto off    = moe::with_w4a8(moe::MoePlan{}, mix, false);
        if (!half.w4a8_gate_up || half.w4a8_down || off.w4a8()) {
            std::cerr << "bank refusals: with_w4a8 on Q4_K / IQ3_XXS frag gave "
                      << moe::plan_name(half) << '\n';
            ++failures;
        }
        mix.expert_policy = ops::LinearPolicy::AllowA4;
        mix.down          = bank(QType::NVFP4, 2048, QuantLayout::RowSplit);
        if (moe::w4a8_bank_refusal(mix, mix.down) == R::Nvfp4A4 &&
            moe::with_w4a8(moe::MoePlan{}, mix, true).w4a8()) {
            std::cerr << "bank refusals: an A4 NVFP4 bank let the Q4_K stage take W4A8\n";
            ++failures;
        }
        // An explicit plan with the Q4_K stage alone on the tier is refused the same way.
        moe::MoePlan gate_up_only;
        gate_up_only.w4a8_gate_up = true;
        if (moe::w4a8_bank_refusal(mix, mix.down) == R::Nvfp4A4 &&
            moe::w4a8_stages_admitted(gate_up_only, mix)) {
            std::cerr << "bank refusals: an explicit gate/up W4A8 plan passed the A4 veto\n";
            ++failures;
        }
    }

    // Stage routes (#311): what each stage of a plan runs and why not the others. A layer whose
    // gate/up bank is admitted to W4A8 and whose down bank is not: each stage names its own bank's
    // refusal, and a plan with gate/up alone on the tier keeps down on its register-MMA schedule.
    ops::MoeWeights mixed;
    mixed.expert_policy = ops::LinearPolicy::AllowA8;
    mixed.gate_up       = q4k;
    mixed.down          = bank(QType::BF16, 2048, QuantLayout::RowSplit);
    // The two stages on different schedules, so a stage described with the other's is caught.
    moe::MoePlan rmma;
    rmma.down_schedule = moe::schedule_count() - 1;
    const auto routes  = moe::stage_routes(mixed, rmma);
    const bool described =
        routes.gate_up.kernel == moe::MoeStageKernel::RegisterMma &&
        routes.gate_up.name.starts_with("rmma.") && routes.gate_up.w4a8 == R::None &&
        routes.down.w4a8 == R::Format &&
        routes.down.r8 == R::Format && routes.gate_up.r8 == R::None &&
        routes.gate_up.schedule == 0 && routes.down.schedule == rmma.down_schedule &&
        routes.gate_up.name != routes.down.name &&
        routes.gate_up.name + "|" + routes.down.name == moe::plan_name(rmma);
    moe::MoePlan r8 = rmma;
    r8.gate_up_r8   = 0;
    const auto r8_routes = moe::stage_routes(mixed, r8);
    moe::MoePlan half = rmma;
    half.w4a8_gate_up = true;
    const auto half_routes = moe::stage_routes(mixed, half);
    // A layer of two Q4_K banks: down on R8, and both stages on the W4A8 tier.
    ops::MoeWeights both;
    both.expert_policy = ops::LinearPolicy::AllowA8;
    both.gate_up       = q4k;
    both.down          = q4k;
    moe::MoePlan down_r8 = rmma;
    down_r8.down_r8      = moe::r8_schedule_count() - 1;
    const auto down_routes = moe::stage_routes(both, down_r8);
    moe::MoePlan tier = rmma;
    tier.w4a8_gate_up = tier.w4a8_down = true;
    const auto tier_routes = moe::stage_routes(both, tier);
    if (!described || r8_routes.gate_up.kernel != moe::MoeStageKernel::R8 ||
        !r8_routes.gate_up.name.starts_with("r8.") ||
        r8_routes.down.kernel != moe::MoeStageKernel::RegisterMma ||
        down_routes.down.kernel != moe::MoeStageKernel::R8 ||
        down_routes.down.schedule != down_r8.down_r8 ||
        down_routes.gate_up.kernel != moe::MoeStageKernel::RegisterMma ||
        down_routes.gate_up.name + "|" + down_routes.down.name != moe::plan_name(down_r8) ||
        tier_routes.gate_up.kernel != moe::MoeStageKernel::W4a8 ||
        tier_routes.down.kernel != moe::MoeStageKernel::W4a8 || tier_routes.gate_up.schedule != -1 ||
        tier_routes.down.schedule != -1 || tier_routes.gate_up.name != "w4a8" ||
        moe::plan_name(tier) != moe::plan_name(rmma) + "|w4a8" ||
        half_routes.gate_up.kernel != moe::MoeStageKernel::W4a8 ||
        half_routes.down.kernel != moe::MoeStageKernel::RegisterMma ||
        half_routes.down.schedule != rmma.down_schedule ||
        moe::plan_name(half) != moe::plan_name(rmma) + "|w4a8.gate_up") {
        std::cerr << "stage routes: " << routes.gate_up.name << " / " << routes.down.name << ", "
                  << r8_routes.gate_up.name << ", " << down_routes.down.name << ", "
                  << tier_routes.gate_up.name << ", " << moe::plan_name(half) << '\n';
        ++failures;
    }
    if (failures == 0) {
        std::cout << "bank refusals: each bank names the first check that keeps it off R8 or W4A8\n";
    }
    return failures;
}

// Distinct counts straddle the independent planner's publication boundary.
// Priority ties follow the increasing expert id, including the last partial tile.
int check_stage_priority() {
    namespace m     = ops::detail::moe;
    using Byte      = std::uint8_t;
    using Ptr       = const Byte*;
    constexpr int n = 273, planes = 6, stride = 16 * planes, slots = 79;
    const DeviceContext dev;
    const auto s = dev.stream;
    DeviceBuffer bank(n * stride), staging(slots * stride), in(n * planes * sizeof(Ptr)),
        out(in.bytes), ids(n * 3 * sizeof(int)), plan(ops::kMoeStagePlanBytes);
    m::StageArgs a{};
    a.plan          = plan.p;
    a.planes        = planes;
    a.experts       = n;
    a.staging       = static_cast<Byte*>(staging.p);
    a.slot_bytes    = stride;
    a.staging_slots = slots;
    a.arena_begin   = a.staging;
    a.arena_end     = a.staging + staging.bytes;
    a.ids           = static_cast<int*>(ids.p);
    std::vector<Ptr> source(n * planes);
    std::vector<Byte> payload(bank.bytes);
    std::iota(payload.begin(), payload.end(), Byte{1});
    for (int q = 0; q < planes; ++q) {
        if (q % 3 == 0) {
            a.tables[q / 3] = static_cast<Ptr*>(in.p) + q * n;
            a.out[q / 3]    = static_cast<Ptr*>(out.p) + q * n;
        }
        a.at[q]     = 16 * q;
        a.chunks[q] = 1;
        ++a.chunks_per_expert;
        for (int e = 0; e < n; ++e)
            source[q * n + e] = static_cast<Byte*>(bank.p) + stride * e + 16 * q;
    }
    check(cudaMemcpyAsync(in.p, source.data(), in.bytes, cudaMemcpyHostToDevice, s),
          "bank pointers");
    check(cudaMemcpyAsync(bank.p, payload.data(), bank.bytes, cudaMemcpyHostToDevice, s),
          "bank bytes");
    for (int count : {127, 128, 129, 273}) {
        std::vector<int> request, order(count);
        for (int e = count; e-- > 0;) request.insert(request.end(), 1 + e % 3, e);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [](int l, int r) { return l % 3 > r % 3; });
        std::vector<Ptr> expect(n * planes), actual(n * planes);
        std::vector<Byte> bytes(staging.bytes), want(staging.bytes);
        for (int rank = 0; rank < count; ++rank) {
            const int e = order[rank];
            if (rank < slots)
                std::copy_n(payload.data() + stride * e, stride, want.data() + stride * rank);
            for (int q = 0; q < planes; ++q)
                expect[q * n + e] =
                    rank < slots ? a.staging + stride * rank + 16 * q : source[q * n + e];
        }
        a.assignments = static_cast<int>(request.size());
        check(cudaMemcpyAsync(ids.p, request.data(), request.size() * sizeof(int),
                              cudaMemcpyHostToDevice, s),
              "stage ids");
        check(cudaMemsetAsync(out.p, 0, out.bytes, s), "clear stage table");
        check(cudaMemsetAsync(staging.p, 0, staging.bytes, s), "clear staging slots");
        m::launch_stage(a, 3, false, s);
        check(cudaMemcpyAsync(actual.data(), out.p, out.bytes, cudaMemcpyDeviceToHost, s),
              "stage pointers");
        check(cudaMemcpyAsync(bytes.data(), staging.p, staging.bytes, cudaMemcpyDeviceToHost, s),
              "stage payload");
        check(cudaStreamSynchronize(s), "independent priority");
        if (actual != expect || bytes != want) {
            std::cerr << "stage order or payload mismatch at " << count << " distinct experts\n";
            return 1;
        }
    }
    return 0;
}

// The columns of a prompt's experts on the register MMA go by the slots an expert has, where their
// weights are light enough to be read twice (moe.cpp rmma_columns): a layer of 256 experts, eight
// a token.
int check_prefill_columns() {
    if (filtering()) return 0;
    int failures = 0;
    for (const QType q : {QType::GGML_TQ1_0, QType::BF16}) {
        ops::MoeWeights w;
        w.router        = stand_in_weight(QType::BF16, 256, 2048);
        w.gate_up       = stand_in_weight(q, 256 * 2 * 512, 2048);
        w.down          = stand_in_weight(q, 256 * 2048, 512);
        w.expert_policy = ops::LinearPolicy::A16Only; // the register MMA
        ops::MoeConfig config;
        config.top_k = 8;
        for (const auto [tokens, columns] :
             {std::pair{64, 16}, std::pair{384, 16}, std::pair{1024, 32}, std::pair{2048, 64}}) {
            const auto plan = ops::detail::moe::select_plan(w, config, tokens, true);
            const int want  = q == QType::BF16 ? 64 : columns;
            if (plan.volta_hmma || (plan.job_columns == want && !plan.w4a8())) { continue; }
            std::cerr << "prefill columns, " << qname(q) << ", " << tokens
                      << " tokens: " << ops::detail::moe::plan_name(plan) << " of "
                      << plan.job_columns << " slots, expected " << want << '\n';
            ++failures;
        }
    }
    return failures;
}

// Check the last warp's prefix, an incomplete warp and the fallback.
// A held expert takes no slot, and only the first misses fit.
int check_prestage_order() {
    namespace m = ops::detail::moe;
    using Ptr   = const std::uint8_t*;
    for (int e : {63, 255, 256, 257, 511, 512, 513, 831, 1024}) {
        const int cap = e / 2;
        DeviceBuffer bank(16 * e), arena(16), staging(16 * cap), plan(m::kStagePlanBytes);
        DeviceBuffer table(6 * e * sizeof(Ptr)), slots(e * sizeof(int));
        std::vector<std::uint8_t> data(16 * e), packed(16 * cap), expected(16 * cap);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(i / 16);
        cudaStream_t stream = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        check(cudaMemcpyAsync(bank.p, data.data(), bank.bytes, cudaMemcpyHostToDevice, stream),
              "upload bank");
        std::vector<Ptr> source(6 * e, nullptr);
        std::vector<int> order(e, -1), got(e);
        int next = 0;
        for (int i = 0; i < e; ++i) {
            const bool hit = i % 5 == 1;
            source[i]      = hit ? static_cast<Ptr>(arena.p) : static_cast<Ptr>(bank.p) + 16 * i;
            if (hit || next >= cap) continue;
            order[i] = next;
            std::copy_n(data.data() + 16 * i, 16, expected.data() + 16 * next++);
        }
        check(cudaMemcpyAsync(table.p, source.data(), table.bytes, cudaMemcpyHostToDevice, stream),
              "upload table");
        m::StageArgs a{};
        a.experts       = e;
        a.plan          = plan.p;
        a.tables[0]     = static_cast<Ptr*>(table.p);
        a.tables[1]     = a.tables[0] + 3 * e;
        a.arena_begin   = static_cast<Ptr>(arena.p);
        a.arena_end     = a.arena_begin + 16;
        a.staging       = static_cast<std::uint8_t*>(staging.p);
        a.staging_slots = cap;
        a.slot_bytes    = 16;
        a.chunks[0] = a.chunks_per_expert = 1;
        m::launch_prestage(a, static_cast<int*>(slots.p), 1, stream);
        check(cudaMemcpyAsync(got.data(), slots.p, slots.bytes, cudaMemcpyDeviceToHost, stream),
              "prestage order");
        check(cudaMemcpyAsync(packed.data(), staging.p, staging.bytes, cudaMemcpyDeviceToHost,
                              stream),
              "prestage payload");
        check(cudaStreamSynchronize(stream), "wait for results");
        check(cudaStreamDestroy(stream), "destroy stream");
        if (got != order || packed != expected) {
            std::cerr << "Prestage order or copied bytes differ at E=" << e << "\n";
            return 1;
        }
    }
    return 0;
}

// A prompt's calls and the copies they start for the next layer (ops::MoePrestage) into the staging
// of the experts' cache, whose next user may be a recorded round, which waits for none (#2359). Two
// layers of a target and a drafter's block.
int check_cache_prestage() {
    Case c;
    c.label          = "cache prestage q4 E32 k4 H256 F64";
    c.experts        = 32;
    c.top_k          = 4;
    c.hidden         = 256;
    c.inter          = 64;
    c.shared_inter   = 0;
    c.gate_up        = QType::Q4_G64_FP16;
    c.down           = QType::Q4_G64_FP16;
    c.config.top_k   = 4;
    c.router_bias    = false;
    c.selection_bias = false;
    c.expert_scale   = false;
    c.expert_bias    = false;
    c.shared_gate    = false;
    c.epilogue       = ops::MoeEpilogue::Store;
    if (filtered_out(c.label)) { return 0; }
    if (check_borrowed_slots() != 0) return 1;
    constexpr std::int32_t kWide = 128; // 16 assignments an expert: a prompt's call
    const auto x = random_bf16(static_cast<std::size_t>(kWide) * c.hidden, 71, -1.0, 1.0);
    std::vector<Layer> layers;
    std::vector<std::vector<std::uint16_t>> want;
    for (std::uint32_t i = 0; i < 3; ++i) { layers.push_back(make_layer(c, 81 + 20 * i)); }
    for (const Layer& l : layers) { want.push_back(run_op(c, l, x, 0, kWide, {}).out); }
    if (check_stage_priority()) return 1;
    // The banks in mapped host memory, where the offload keeps them.
    std::vector<PinnedHostBuffer> banks;
    for (Layer& l : layers) {
        for (Weight* w : {&l.weights.gate_up, &l.weights.down}) {
            const auto plane  = ops::moe_expert_plane_bytes(*w, c.experts);
            const auto mapped = [&](const void*& at, std::size_t bytes) {
                if (bytes == 0) { return; }
                PinnedHostBuffer& host = banks.emplace_back(bytes);
                check(cudaMemcpy(host.data(), at, bytes, cudaMemcpyDeviceToHost), "bank");
                at = host.device();
            };
            mapped(w->qdata, plane[0] * c.experts);
            mapped(w->qhigh, plane[1] * c.experts);
            mapped(w->scales, plane[2] * c.experts);
        }
    }
    if (check_cpu_priority()) return 1;
    // Eight slots a layer.
    const std::size_t slot = ops::moe_expert_slot(layers[0].weights, c.experts).bytes;
    models::ExpertCache cache({&layers[0].weights, &layers[1].weights, &layers[2].weights},
                              /*keys_only=*/1, 3 * 8 * slot);
    int failures      = 0;
    const auto expect = [&](bool ok, const char* what) {
        if (ok) { return; }
        std::cerr << c.label << ": " << what << '\n';
        ++failures;
    };
    failures += check_prestage_order();
    const ops::MoePrestage& pre = *layers[0].weights.prestage;
    expect(run_op(c, layers[0], x, 0, kWide, {}).out == want[0], "the first layer: bytes differ");
    expect(pre.pending == &layers[1].weights, "no copies for the target's next layer");
    expect(run_op(c, layers[1], x, 0, kWide, {}).out == want[1], "with its copies: bytes differ");
    expect(pre.pending == nullptr, "copies for a drafter's block, which no prompt call takes");

    failures += check_cpu_activations();

    // A prompt call that ends before the layer its copies are for. They stand behind a host
    // function here, as they do behind a slow link; the next round has to wait for them.
    struct Hold {
        std::atomic<bool> go{false};
        cudaStream_t stream = nullptr;

        ~Hold() {
            go = true;
            (void)cudaStreamSynchronize(stream);
        }
    } hold;

    DeviceBuffer in(x.size() * 2), out(x.size() * 2);
    in.copy_from_host(x.data(), in.bytes);
    const Tensor tx(in.p, DType::BF16, {c.hidden, kWide});
    Tensor tout(out.p, DType::BF16, {c.hidden, kWide});
    DeviceArena workspace(ops::moe_workspace_bytes(layers[0].weights, c.config, kWide, kWide) +
                          256);
    cudaStream_t rounds = nullptr;
    check(cudaStreamCreateWithFlags(&rounds, cudaStreamNonBlocking), "stream");
    hold.stream = pre.stream;
    check(cudaLaunchHostFunc(
              pre.stream,
              [](void* go) {
                  while (!static_cast<std::atomic<bool>*>(go)->load()) {
                      std::this_thread::yield();
                  }
              },
              &hold.go),
          "hold the copies");
    ops::moe(tx, layers[0].weights, c.config, c.epilogue, tout, workspace, rounds);
    check(cudaStreamSynchronize(rounds), "prompt call");
    expect(pre.pending == &layers[1].weights, "no copies left behind: nothing tested");
    cache.between_rounds(rounds);
    expect(cudaStreamQuery(rounds) == cudaErrorNotReady && pre.pending == nullptr,
           "a round does not wait for the copies left behind");
    ops::moe(tx, layers[0].weights, c.config, c.epilogue, tout, workspace, rounds);
    hold.go = true;
    check(cudaStreamSynchronize(rounds), "round");
    std::vector<std::uint16_t> got(x.size());
    check(cudaMemcpy(got.data(), out.p, out.bytes, cudaMemcpyDeviceToHost), "download");
    expect(got == want[0], "the round after them: bytes differ");
    (void)cudaStreamDestroy(rounds);
    return failures;
}

// Prestaged experts with three tables, missing optional planes, repeated
// assignments and an uncovered slot. Inactive entries retain their sentinel.
int check_prestaged_tables() {
    namespace m     = ops::detail::moe;
    using Ptr       = const std::uint8_t*;
    constexpr int e = 129, n = 9 * e;
    DeviceBuffer bank(16 * e), arena(16), staging(16 * n), plan(m::kStagePlanBytes);
    DeviceBuffer table(n * sizeof(Ptr)), out(table.bytes), slots(e * sizeof(int)),
        stats(8 * sizeof(unsigned long long));
    const std::array<int, 5> routed{0, 31, 128, 31, 97};
    DeviceBuffer ids(sizeof(routed));
    std::vector<int> index(e, -1);
    index[31]  = 5;
    index[128] = 3;
    std::vector<Ptr> source(n, nullptr), expected(n, static_cast<Ptr>(bank.p) + 1), got(n);
    m::StageArgs a{};
    a.experts          = e;
    a.plan             = plan.p;
    a.planes           = 9;
    a.arena_begin      = static_cast<Ptr>(arena.p);
    a.arena_end        = a.arena_begin + 16;
    a.prestage         = static_cast<std::uint8_t*>(staging.p);
    a.prestage_slot_of = static_cast<int*>(slots.p);
    a.slot_bytes       = 9 * 16;
    a.ids              = static_cast<int*>(ids.p);
    a.assignments      = 5;
    a.stats            = static_cast<unsigned long long*>(stats.p);
    for (int q = 0; q < 9; ++q) {
        a.at[q] = 16 * q;
        if (q % 3 == 0) {
            a.tables[q / 3] = static_cast<Ptr*>(table.p) + q * e;
            a.out[q / 3]    = static_cast<Ptr*>(out.p) + q * e;
        }
        for (int i = 0; i < e; ++i)
            if (q % 3 != 1)
                source[q * e + i] = i == 0 ? a.arena_begin : static_cast<Ptr>(bank.p) + 16 * i;
    }
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    check(cudaMemcpyAsync(table.p, source.data(), table.bytes, cudaMemcpyHostToDevice, stream),
          "upload table");
    check(cudaMemcpyAsync(out.p, expected.data(), out.bytes, cudaMemcpyHostToDevice, stream),
          "upload out");
    check(cudaMemcpyAsync(slots.p, index.data(), slots.bytes, cudaMemcpyHostToDevice, stream),
          "upload slots");
    check(cudaMemcpyAsync(ids.p, routed.data(), ids.bytes, cudaMemcpyHostToDevice, stream),
          "upload ids");
    check(cudaStreamSynchronize(stream), "finish reading expected sentinel");
    check(cudaMemsetAsync(stats.p, 0, stats.bytes, stream), "clear counters");
    for (int i : routed)
        for (int q = 0; q < 9; ++q) {
            auto p = source[q * e + i];
            expected[q * e + i] =
                (index[i] >= 0 && p) ? a.prestage + a.slot_bytes * index[i] + a.at[q] : p;
        }
    m::launch_stage(a, 1, false, stream);
    std::array<unsigned long long, 8> counters{};
    check(cudaMemcpyAsync(got.data(), out.p, out.bytes, cudaMemcpyDeviceToHost, stream),
          "prestaged tables");
    check(cudaMemcpyAsync(counters.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost, stream),
          "prestaged stats");
    check(cudaStreamSynchronize(stream), "wait for results");
    check(cudaStreamDestroy(stream), "destroy stream");
    if (got != expected || counters != std::array<unsigned long long, 8>{0, 0, 0, 0, 1, 4, 3, 0}) {
        std::cerr << "Prestaged tables or counters differ\n";
        return 1;
    }
    return 0;
}

// Two MoE layers in flight on one GPU at once (#882), as two engines run them: each its own stream
// and workspace, E = 128 at T = 1 and E = 256 at T = 4 (router grids of 32 and 64 CTAs). The words
// that a grid's CTAs leave one another (the SIMT router's logits, the tickets of the R8 down
// stage's fused combine) are each call's own, so every call gives the bytes it gives alone. On
// words that both grids shared, one would route on the other's logits: every call takes the next of
// three inputs, so those are another input's. Eager calls first, then each stream's calls replayed
// from its graph (the words' addresses fixed in the graph, one workspace per stream).
int check_concurrent_streams() {
    namespace mo           = ops::detail::moe;
    constexpr int kInputs  = 3;   // a call's x is input (call % kInputs)
    constexpr int kCalls   = 8;   // calls a stream holds between two synchronizations
    constexpr int kEager   = 250; // rounds of kCalls eager calls per stream
    constexpr int kReplays = 250; // replays of each stream's graph of kCalls calls

    struct Side {
        Case c;
        Layer l;
        std::int32_t t = 0;
        std::vector<DeviceBuffer> x, out;
        std::vector<std::vector<std::uint16_t>> want; // per input, the call alone
        ops::detail::moe::MoePlan plan;
        cudaStream_t stream = nullptr;
        std::unique_ptr<DeviceArena> workspace;
        cudaGraphExec_t graph = nullptr;
        int wrong             = 0;
    };

    const auto make_case = [](std::int32_t experts) {
        Case c;
        c.label        = "streams q4 a8 E" + std::to_string(experts) + " k8 H1024 F64";
        c.experts      = experts;
        c.top_k        = 8;
        c.hidden       = 1024;
        c.inter        = 64;
        c.shared_inter = 0;
        c.gate_up      = QType::Q4_G64_FP16;
        c.down         = QType::Q4_G64_FP16;
        // A8: both stages on R8 where the banks take it (below), whose down stage combines in
        // its epilogue (no shared expert).
        c.expert_policy  = ops::LinearPolicy::AllowA8;
        c.config.top_k   = 8;
        c.router_bias    = false;
        c.selection_bias = false;
        c.expert_scale   = false;
        c.expert_bias    = false;
        c.shared_gate    = false;
        c.epilogue       = ops::MoeEpilogue::Store;
        return c;
    };
    const std::array<std::int32_t, 2> experts{128, 256};
    // The two cases run together: a case filter selects the check when it matches either label.
    if (filtering()) {
        bool selected = false;
        for (const std::int32_t e : experts)
            selected = !filtered_out(make_case(e).label) || selected;
        if (!selected) return 0;
    }
    int failures = 0;
    std::array<Side, 2> sides;
    const std::array<std::int32_t, 2> widths{1, 4};
    for (std::size_t s = 0; s < sides.size(); ++s) {
        Side& side              = sides[s];
        side.c                  = make_case(experts[s]);
        side.l                  = make_layer(side.c, 4100U + static_cast<std::uint32_t>(s));
        side.t                  = widths[s];
        const std::size_t bytes = static_cast<std::size_t>(side.t) * side.c.hidden * 2;
        // The default plan with both stages on R8 (as check_r8 forces them): the fused combine's
        // run tickets too.
        side.plan             = mo::select_plan(side.l.weights, side.c.config, side.t, false);
        side.plan.gate_up_r8  = 0;
        side.plan.down_r8     = 0;
        side.plan.volta_hmma  = false;
        side.plan.job_columns = mo::plan_job_columns(side.plan);
        check(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking), "stream");
        side.workspace = std::make_unique<DeviceArena>(std::max<std::size_t>(
            ops::moe_workspace_bytes(side.l.weights, side.c.config, side.t, side.t), 256));
        for (int i = 0; i < kInputs; ++i) {
            const auto x =
                random_bf16(bytes / 2, 4200U + static_cast<std::uint32_t>(10 * s + i), -1.0, 1.0);
            side.x.emplace_back(bytes);
            side.x.back().copy_from_host(x.data(), bytes);
            // The call alone (one stream, nothing beside it), against the oracle.
            const Run run    = run_op(side.c, side.l, x, 0, side.t, {}, &side.plan);
            const auto& plan = side.plan;
            const std::string label =
                side.c.label + " T=" + std::to_string(side.t) + " input " + std::to_string(i);
            failures +=
                compare_run(side.c, side.l, x, {}, 0, side.t, run, a8_stages(side.c, plan), label);
            side.want.push_back(run.out);
            if (i == 0) {
                const bool simt = mo::moe_router_kernel(side.l.weights, side.c.config, plan,
                                                        side.t) == mo::MoeRouterKernel::Simt;
                std::cout << label << ": plan " << mo::plan_name(plan) << ", SIMT router "
                          << (simt ? "yes" : "no") << ", routes in the router "
                          << (simt && mo::short_route(side.c.experts, side.c.top_k) ? "yes" : "no")
                          << ", fused combine "
                          << (plan.down_r8 >= 0 && mo::moe_r8_down_fuses_combine(
                                                       side.l.weights, side.c.config, plan.down_r8)
                                  ? "yes"
                                  : "no")
                          << '\n';
            }
        }
        for (int i = 0; i < kCalls; ++i) side.out.emplace_back(bytes);
    }
    const auto enqueue = [&](Side& side, int call) {
        Tensor tx(side.x[static_cast<std::size_t>(call % kInputs)].p, DType::BF16,
                  {side.c.hidden, side.t});
        Tensor tout(side.out[static_cast<std::size_t>(call)].p, DType::BF16,
                    {side.c.hidden, side.t});
        mo::moe_with_plan(tx, side.l.weights, side.c.config, side.c.epilogue, tout, *side.workspace,
                          side.stream, side.plan);
    };
    const auto collect = [&](Side& side) {
        check(cudaStreamSynchronize(side.stream), "streams sync");
        for (int i = 0; i < kCalls; ++i) {
            std::vector<std::uint16_t> got(static_cast<std::size_t>(side.t) * side.c.hidden);
            // On the side's own stream: the legacy stream does not order with a non-blocking one.
            check(cudaMemcpyAsync(got.data(), side.out[static_cast<std::size_t>(i)].p,
                                  got.size() * 2, cudaMemcpyDeviceToHost, side.stream),
                  "streams download");
            check(cudaMemsetAsync(side.out[static_cast<std::size_t>(i)].p, 0xff, got.size() * 2,
                                  side.stream),
                  "streams poison");
            check(cudaStreamSynchronize(side.stream), "streams download sync");
            if (got != side.want[static_cast<std::size_t>(i % kInputs)]) ++side.wrong;
        }
    };
    // Eager: the two streams' calls enqueued in turn, so their grids overlap.
    for (int round = 0; round < kEager; ++round) {
        for (int i = 0; i < kCalls; ++i) {
            for (Side& side : sides) enqueue(side, i);
        }
        for (Side& side : sides) collect(side);
    }
    for (const Side& side : sides) {
        std::cout << side.c.label << " T=" << side.t << ": " << side.wrong << " of "
                  << kEager * kCalls << " eager calls beside the other stream differ from the call "
                  << "alone (must be 0)\n";
        failures += side.wrong != 0 ? 1 : 0;
    }
    // Graphs: each stream's kCalls calls captured once, both replayed together.
    for (Side& side : sides) {
        side.wrong        = 0;
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(side.stream, cudaStreamCaptureModeThreadLocal), "capture");
        for (int i = 0; i < kCalls; ++i) enqueue(side, i);
        check(cudaStreamEndCapture(side.stream, &graph), "end capture");
        check(cudaGraphInstantiate(&side.graph, graph, nullptr, nullptr, 0), "instantiate");
        check(cudaGraphDestroy(graph), "destroy graph");
    }
    for (int replay = 0; replay < kReplays; ++replay) {
        for (Side& side : sides) check(cudaGraphLaunch(side.graph, side.stream), "replay");
        for (Side& side : sides) collect(side);
    }
    for (Side& side : sides) {
        std::cout << side.c.label << " T=" << side.t << ": " << side.wrong << " of "
                  << kReplays * kCalls << " graph-replayed calls beside the other stream differ "
                  << "from the call alone (must be 0)\n";
        failures += side.wrong != 0 ? 1 : 0;
        check(cudaGraphExecDestroy(side.graph), "destroy graph exec");
        check(cudaStreamDestroy(side.stream), "destroy stream");
    }
    return failures;
}

// --part random0|random1|random2|layers runs one share of the cases, no argument all of them:
// ctest runs the four shares apart (tests/ops/tests.cmake), 125 s in one process on the RTX 5090.
// Every random case is still drawn in each share, so the generator's sequence never moves.
// Keep the plan and K order fixed. Doubling a job's capacity gives
// each job two sub-tiles, forcing the original decoder. At T <= 8 no
// expert spans a second job in either run.
int check_iq1_gate(const Case& c, std::uint32_t seed) {
    if (filtered_out(c.label)) return 0;
    namespace moe       = ops::detail::moe;
    const Layer l       = make_layer(c, seed);
    const auto x        = random_bf16(8U * c.hidden, seed + 21, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    int failures        = 0;
    for (const auto* name :
         {"rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16", "rmma.m1.n1.w4x1|rmma.m1.n1.w4x1|a16"}) {
        const auto plan = moe::parse_plan(name, c.hidden).value();
        auto control    = plan;
        control.job_columns *= 2;
        for (const int t : {1, 3, 8}) {
            const Run run    = run_op(c, l, x, 0, t, residual, &plan);
            const Run ref    = run_op(c, l, x, 0, t, residual, &control);
            const auto label = c.label + " " + name + " T=" + std::to_string(t);
            failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, plan), label);
            if (ref.out != run.out) {
                std::cerr << label << ": bytes differ from the original decoder\n";
                ++failures;
            }
        }
    }
    return failures;
}

int check_expert_filter() {
    Case c{};
    c.label = "Inkling expert filter";
    if (filtered_out(c.label)) return 0;
    c.experts = 12;
    c.hidden  = 512;
    c.inter   = 256;
    c.top_k = c.config.top_k = 8;
    c.gate_up = c.down  = QType::Q8_G32_FP16;
    c.config.activation = ops::MoeActivation::SwiGlu;
    c.epilogue          = ops::MoeEpilogue::Store;
    const auto l        = make_layer(c, 1400U);
    const int h         = c.hidden;
    std::vector<float> taps(4 * h);
    for (int i = 0; i < 4 * h; ++i) taps[i] = float(i % 41 - 20) / 32.0F;
    DeviceBuffer dw(taps.size() * sizeof(float));
    dw.copy_from_host(taps.data(), dw.bytes);
    const Tensor weight(dw.p, DType::FP32, {4, h});
    int failures = 0;
    for (int t : {1, 2, 4, 7, 8, 9, 12, 16, 17}) {
        const int rows     = t == 12 ? 16 : t == 4 ? 8 : 4;
        const int keep     = t - 1;
        const auto x       = random_bf16(t * h, 1420U + t, -1, 1);
        const auto skip    = random_bf16(x.size(), 1430U + t, -1, 1);
        const auto history = random_bf16(rows * h, 1440U + t, -1, 1);
        std::vector<int> positions(t);
        std::iota(positions.begin(), positions.end(), 17);
        DeviceBuffer dx(x.size() * 2), dr(dx.bytes), dy(dx.bytes), dz(dx.bytes);
        DeviceBuffer ring(history.size() * 2), pos(t * sizeof(int)), stored(sizeof(int));
        dx.copy_from_host(x.data(), dx.bytes);
        dr.copy_from_host(skip.data(), dr.bytes);
        pos.copy_from_host(positions.data(), pos.bytes);
        stored.copy_from_host(&keep, stored.bytes);
        ops::Inkling2ConvState st{.data      = ring.p,
                                  .stride    = h,
                                  .rows      = rows,
                                  .positions = static_cast<int*>(pos.p),
                                  .stored    = rows > 4 ? static_cast<int*>(stored.p) : nullptr};
        const Tensor input(dx.p, DType::BF16, {h, t});
        const Tensor residual(dr.p, DType::BF16, {h, t, 1});
        Tensor tmp(dy.p, DType::BF16, {h, t}), out(dz.p, DType::BF16, {h, t, 1});
        const auto reference = run_op(c, l, x, 0, t, skip);
        dy.copy_from_host(reference.out.data(), dy.bytes);
        ring.copy_from_host(history.data(), ring.bytes);
        ops::inkling2_conv(tmp.view({h, t, 1}), weight, {}, 1, st, out, nullptr, &residual);
        const auto read = [](const DeviceBuffer& d) {
            std::vector<std::uint16_t> result(d.bytes / 2);
            check(cudaMemcpy(result.data(), d.p, d.bytes, cudaMemcpyDeviceToHost), "filter");
            return result;
        };
        const auto expected = read(dz), state = read(ring);
        ring.copy_from_host(history.data(), ring.bytes);
        check(cudaMemset(dy.p, 0xff, dy.bytes), "poison temporary");
        check(cudaMemset(dz.p, 0xff, dz.bytes), "poison output");
        DeviceArena work(std::max<std::size_t>(reference.capacity, 256));
        ops::inkling2_moe_conv(input, l.weights, c.config, tmp, work, weight, st, residual, out,
                               nullptr);
        const auto values = read(dy);
        const bool kept =
            std::all_of(values.begin(), values.end(), [](auto v) { return v == 0xffffU; });
        if (read(dz) != expected || read(ring) != state || kept != (t <= 16)) {
            std::cerr << c.label << " at T=" << t << " consumed=" << kept << '\n';
            ++failures;
        }
    }
    return failures;
}

// With both experts selected each token, force one or two subtiles of the same K split.
// Both calls use A16 and the same weights. The wider job uses the original decoder.
int check_nvfp4_down_shift(int inter, int down, bool split, bool bias = false, int hidden = 512) {
    Case c{};
    c.label = "NVFP4 Down shift F" + std::to_string(inter) + " schedule " + std::to_string(down) +
              (split ? " split" : " global") + (bias ? " biased" : "") +
              (hidden != 512 ? " H" + std::to_string(hidden) : "");
    if (filtered_out(c.label)) return 0;
    c.experts = c.top_k = c.config.top_k = 2;
    c.hidden                             = hidden;
    c.inter                              = inter;
    c.gate_up = c.down  = QType::NVFP4;
    c.config.activation = ops::MoeActivation::SwiGlu;
    c.expert_bias       = bias;
    c.split_divisors    = split;
    c.epilogue          = ops::MoeEpilogue::Store;
    const auto seed     = 900U + static_cast<std::uint32_t>(inter);
    const Layer l       = make_layer(c, seed);
    const auto x        = random_bf16(17U * c.hidden, seed + 21, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    ops::detail::moe::MoePlan plan{};
    plan.gate_up_schedule = ops::detail::moe::streaming_schedule(c.hidden);
    plan.down_schedule    = down;
    auto control          = plan;
    control.job_columns   = 16;
    int failures          = 0;
    for (const int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17}) {
        const Run run    = run_op(c, l, x, 0, t, residual, &plan);
        const Run ref    = run_op(c, l, x, 0, t, residual, &control);
        const auto label = c.label + " T=" + std::to_string(t);
        failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, plan), label);
        if (ref.out != run.out) {
            std::cerr << label << ": bytes differ from two-subtile jobs\n";
            ++failures;
        }
    }
    return failures;
}

// H = 2688, K = 2816 in padded Nemotron-H banks. The input may start a
// single BF16 past an allocation's base. Exercise the original fallback too.
int check_padded_input() {
    constexpr std::size_t h = 2688, k = 2816, rows = 33;
    std::vector<std::uint16_t> x(rows * h + 1), y(rows * k + 2);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<std::uint16_t>(i);
    DeviceBuffer input(x.size() * 2), out(y.size() * 2);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    check(cudaMemcpyAsync(input.p, x.data(), input.bytes, cudaMemcpyHostToDevice, stream),
          "padded input");
    for (int offset : {0, 1}) {
        check(cudaMemsetAsync(out.p, 0x55, out.bytes, stream), "padded guard");
        ops::detail::moe::launch_padded_input(static_cast<std::uint16_t*>(input.p) + offset, h, k,
                                              rows, static_cast<std::uint16_t*>(out.p) + offset,
                                              stream);
        check(cudaMemcpyAsync(y.data(), out.p, out.bytes, cudaMemcpyDeviceToHost, stream),
              "widened row");
        check(cudaStreamSynchronize(stream), "wait for results");
        for (std::size_t i = 0; i < y.size(); ++i) {
            const auto at   = i - offset;
            const auto want = at >= rows * k ? 0x5555U
                              : at % k >= h  ? 0U
                                             : x[offset + (at / k) * h + at % k];
            if (y[i] != want) {
                std::cerr << "Padded BF16 input differs at " << i << "\n";
                check(cudaStreamDestroy(stream), "destroy stream");
                return 1;
            }
        }
    }
    check(cudaStreamDestroy(stream), "destroy stream");
    return 0;
}

// Layers whose gates and ups are two banks (MoeWeights::up): on every route of every width, under
// the A16 and the A8 policy, against the oracle, and a token's bytes the same in every call. The
// pairs are those of unsloth's Qwen4 35B files of 28 December 2026 and wider ones a GGUF may mix.
int check_halves() {
    int failures = 0;

    struct Pair {
        const char* name;
        QType gate, up, down;
        ops::MoeActivation activation = ops::MoeActivation::SwiGlu;
        bool frag                     = false;
    };

    const std::vector<Pair> pairs{
        {"iq2_xxs+iq2_xs", QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS, QType::GGML_IQ2_XS},
        {"iq2_s+iq3_s", QType::GGML_IQ2_S, QType::GGML_IQ3_S, QType::GGML_IQ3_XXS},
        {"iq2_s+iq3_s frag", QType::GGML_IQ2_S, QType::GGML_IQ3_S, QType::GGML_IQ3_XXS,
         ops::MoeActivation::SwiGlu, true},
        {"iq2_xxs+iq2_s", QType::GGML_IQ2_XXS, QType::GGML_IQ2_S, QType::GGML_IQ2_XS},
        {"iq1_s+iq2_xs", QType::GGML_IQ1_S, QType::GGML_IQ2_XS, QType::GGML_IQ2_XXS},
        {"iq1_m+iq2_xs", QType::GGML_IQ1_M, QType::GGML_IQ2_XS, QType::GGML_IQ2_XXS},
        {"q4_k+q6_k gelu", QType::GGML_Q4_K, QType::GGML_Q6_K, QType::GGML_Q4_K,
         ops::MoeActivation::GeGluTanh},
        {"q8+q5_k", QType::Q8_G32_FP16, QType::GGML_Q5_K, QType::GGML_Q4_K},
        {"q4_k+q4_0 frag clamped", QType::GGML_Q4_K, QType::GGML_Q4_0, QType::GGML_Q4_0,
         ops::MoeActivation::ClampedSwiGlu, true},
        {"iq3_xxs+iq4_xs situ", QType::GGML_IQ3_XXS, QType::GGML_IQ4_XS, QType::GGML_IQ3_S,
         ops::MoeActivation::Situ},
    };
    std::uint32_t seed = 900U;
    for (const Pair& p : pairs) {
        const bool file = &p - pairs.data() < 3; // the Qwen4 files' pairs, at that model's shape
        Case c;
        c.label        = std::string("two formats ") + p.name + (file ? " E256 k8" : " E64 k8");
        c.experts      = file ? 256 : 64;
        c.top_k        = 8;
        c.hidden       = file ? 2048 : 1024;
        c.inter        = 512;
        c.shared_inter = p.activation == ops::MoeActivation::SwiGlu ? 512 : 0;
        c.gate_up      = p.gate;
        c.up           = p.up;
        c.down         = p.down;
        c.frag_experts = p.frag;
        c.config.top_k = 8;
        c.config.activation = p.activation;
        if (p.activation == ops::MoeActivation::ClampedSwiGlu) { c.config.limit = 7.0F; }
        if (p.activation == ops::MoeActivation::Situ) {
            c.config.alpha = 0.25F;
            c.config.limit = 0.75F;
        }
        c.router_bias = c.selection_bias = c.expert_scale = c.expert_bias = false;
        c.shared_gate                                                     = c.shared_inter > 0;
        c.epilogue = ops::MoeEpilogue::AddResidual;
        // Decode and verify widths, the streaming ones and a prompt's, A16 then A8.
        failures += check_case(c, ++seed, {1, 2, 5, 8, 17, 40, 70});
        failures += check_invariant_profile(c, ++seed);
        Case a8          = c;
        a8.expert_policy = ops::LinearPolicy::AllowA8;
        failures += check_case(a8, ++seed, {1, 2, 5, 8, 17, 40, 70});
        {
            const ops::ScopedPrefillRoutes prefill;
            failures += check_case(c, ++seed, {24, 130});
            failures += check_case(a8, ++seed, {24, 130});
        }
        Case alone         = c; // without a shared expert every token's bytes are compared
        alone.shared_inter = 0;
        alone.shared_gate  = false;
        if (p.gate == QType::GGML_IQ2_XXS && p.up == QType::GGML_IQ2_XS) {
            // Compare both 8-slot A16 halves with two subtiles in the same K order.
            // Keep the gate's BF16 rounding and compare every token's output bytes.
            const ops::ScopedInvariantRoutes invariant(true);
            constexpr auto plan = "rmma.m1.n1.w1x8|rmma.m1.n1.w1x4|a16";
            // The full-block reference supplies no residual. The relocation
            // case below supplies one and exercises AddResidual separately.
            Case tile     = alone;
            tile.epilogue = ops::MoeEpilogue::Store;
            failures += check_iq3_block(tile, 2071U, plan);
            failures += check_relocation(alone, 2073U, {1, 3, 4, 8, 17}, plan);
        }
        failures += check_relocation(alone, ++seed, {1, 2, 8, 33}); // the expert offload's tables
        const Layer l      = make_layer(alone, seed);
        ops::MoeWeights w  = l.weights;
        w.expert_policy    = ops::LinearPolicy::AllowA8;
        if (ops::detail::moe::r8_admits(w, w.gate_up, 1) &&
            ops::detail::moe::r8_admits(w, w.down, 1)) {
            failures += check_r8(alone, ++seed, {1, 4});
        }
    }
    return failures;
}

// The scales of NVFP4 experts that end 32, 64 and 96 rows into a tile of 128, laid out expert by
// expert: each row's are where an expert alone keeps them. The kernels' cases have matrices of
// whole 64 columns, and so experts of whole 64 rows alone.
int check_own_scale_tiles() {
    constexpr std::uint64_t kExperts = 5, kColumns = 192;
    const auto layout = default_weight_layout(QType::NVFP4);
    int failures      = 0;
    for (const std::uint64_t rows : {32U, 160U, 192U, 224U}) {
        const auto geometry = [&](std::uint64_t n) {
            const std::array<std::uint64_t, 2> shape{n, kColumns};
            return weight_geometry(QType::NVFP4, layout, shape);
        };
        const auto all = geometry(kExperts * rows), one = geometry(rows);
        std::vector<std::uint8_t> bank(all.scale_bytes);
        for (std::size_t i = 0; i < bank.size(); ++i) {
            bank[i] = static_cast<std::uint8_t>(i * 2654435761U >> 24U);
        }
        Weight w;
        w.qtype                 = QType::NVFP4;
        w.n                     = static_cast<std::int32_t>(kExperts * rows);
        w.k                     = kColumns;
        w.padded_shape[0]       = w.n;
        w.padded_shape[1]       = w.k;
        w.scales                = bank.data();
        const std::size_t plane = ops::moe_expert_plane_bytes(w, kExperts)[2];
        std::vector<std::uint8_t> own(kExperts * plane);
        ops::moe_own_scale_tiles(w, kExperts, bank.data(), own.data());
        bool same = ops::moe_shares_scale_tiles(w, kExperts) && plane == one.scale_bytes;
        for (std::uint64_t row = 0; same && row < kExperts * rows; ++row) {
            for (std::uint64_t group = 0; group < kColumns / 16; ++group) {
                const auto at   = weight_scale_offset(all, row, group) - all.scale_offset;
                const auto here = weight_scale_offset(one, row % rows, group) - one.scale_offset;
                same            = same && own[row / rows * plane + here] == bank[at];
            }
        }
        if (!same) {
            std::cerr << "nvfp4: experts of " << rows << " rows have other scales alone\n";
            ++failures;
        }
    }
    return failures;
}

// MoeWeights::prompt_a8 over experts recorded A16Only: a prompt's call takes them on the grouped
// W4A8 tier and matches the oracle with both activations quantized; a round's call keeps 16 bits.
int check_prompt_a8(Case c, std::uint32_t seed) {
    c.label += " prompt_a8";
    if (filtered_out(c.label)) return 0;
    c.expert_policy                = ops::LinearPolicy::A16Only;
    Layer l                        = make_layer(c, seed);
    l.weights.prompt_a8            = true;
    constexpr std::int32_t kTokens = 130;
    const auto x = random_bf16(static_cast<std::size_t>(kTokens) * c.hidden, seed + 31, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
    int failures        = 0;
    for (const bool prompt : {true, false}) {
        const ops::ScopedPrefillRoutes profile(prompt);
        const auto plan = ops::detail::moe::select_plan(l.weights, c.config, kTokens, prompt);
        const std::string name = c.label + (prompt ? ", a prompt" : ", a round");
        if (plan.w4a8() != prompt || (!prompt && (plan.gate_up_r8 >= 0 || plan.down_r8 >= 0))) {
            std::cerr << name << ": took " << ops::detail::moe::plan_name(plan) << '\n';
            ++failures;
            continue;
        }
        const Run run = run_op(c, l, x, 0, kTokens, residual);
        failures +=
            compare_run(c, l, x, residual, 0, kTokens, run,
                        prompt ? A8Stages{true, true, false, fp4_banks(c)} : A8Stages{}, name);
        // A prompt read again from a cached prefix ends in a short call: the same bytes.
        for (const std::int32_t t :
             prompt ? std::vector<std::int32_t>{1, 17, 40} : std::vector<std::int32_t>{}) {
            const Run last = run_op(c, l, x, kTokens - t, t, residual);
            if (std::memcmp(last.out.data(),
                            run.out.data() + static_cast<std::size_t>(kTokens - t) * c.hidden,
                            last.out.size() * 2) != 0) {
                std::cerr << name << ": the last " << t << " tokens alone give other bytes\n";
                ++failures;
            }
        }
    }
    // The bound covers a prompt's call whichever profile it is asked under.
    const auto bound = [&](bool prompt) {
        const ops::ScopedPrefillRoutes profile(prompt);
        return ops::moe_workspace_bytes(l.weights, c.config, 1, kTokens);
    };
    if (bound(false) != bound(true)) {
        std::cerr << c.label << ": a round's workspace bound " << bound(false) << ", a prompt's "
                  << bound(true) << '\n';
        ++failures;
    }
    return failures;
}

// The FP16 tile of a prompt's experts (MoePlan::fp16_gate_up, fp16_down): on RTX 30, 40 and 50
// every format it reads, rows that end inside a superblock of 256, both row orders, one up row
// alone, a divisor per expert, and jobs on either side of its two widths; then the byte rule.
int check_fp16() {
    using Q          = QType;
    const auto& d    = device_class();
    const bool older = d.major == 8 && (d.minor == 6 || d.minor == 9);
    // Of four bits and more RTX 50 takes the published int4 alone, and RTX 30 and 40 the others.
    const auto takes = [&](Q q) {
        if (q == Q::NVFP4 || q == Q::GGML_Q4_K || q == Q::GGML_Q5_K) return older;
        if (u4_zp_group(q) != 0) return d.major == 12;
        return older || d.major == 12;
    };
    Case base;
    base.experts       = 12;
    base.top_k         = 4;
    base.shared_inter  = 0;
    base.config.top_k  = base.top_k;
    base.expert_policy = ops::LinearPolicy::AllowA8;
    base.router_bias = base.expert_bias = base.expert_scale = base.shared_gate = false;
    base.selection_bias                                                        = true;
    base.epilogue       = ops::MoeEpilogue::Store;
    base.config.scoring = ops::MoeScoring::Sigmoid;
    std::uint32_t seed  = 4470;
    int failures        = 0;
    const auto run      = [&](Case c, const char* what, bool down = true) {
        c.label = std::string("FP16 experts ") + what;
        const ops::ScopedPrefillRoutes profile(true);
        const Layer l   = make_layer(c, seed);
        const auto plan = ops::detail::moe::select_plan(l.weights, c.config, 130, true);
        if (plan.fp16_gate_up != takes(c.gate_up) || plan.fp16_down != (down && takes(c.down))) {
            std::cerr << c.label << ": took " << ops::detail::moe::plan_name(plan) << '\n';
            ++failures;
        }
        // At 17 and 30 tokens most jobs have at most 8 and 16 slots, which narrow_tile takes.
        failures += check_case(c, seed, {1, 17, 30, 90, 130, 400});
        failures += check_invariance(c, seed);
        // The expert offload does not move the published int4 banks (moe_expert_plane_bytes).
        if (u4_zp_group(c.gate_up) == 0 && u4_zp_group(c.down) == 0) {
            failures += check_relocation(c, seed, {1, 17, 90});
        }
        seed += 10;
    };
    using Act         = ops::MoeActivation;
    const auto shaped = [&](Q gate_up, Q down, int hidden, int inter, Act act) {
        Case c              = base;
        c.gate_up           = gate_up;
        c.down              = down;
        c.hidden            = hidden;
        c.inter             = inter;
        c.config.activation = act;
        return c;
    };
    run(shaped(Q::NVFP4, Q::NVFP4, 512, 320, Act::SwiGlu), "nvfp4 F320");
    run(shaped(Q::NVFP4, Q::NVFP4, 448, 192, Act::GeGluTanh), "nvfp4 H448 F192");
    Case c                  = shaped(Q::NVFP4, Q::NVFP4, 256, 512, Act::SwiGlu);
    c.split_divisors        = true;
    c.config.gate_up_layout = ops::MoeGateUpLayout::Interleaved;
    run(c, "nvfp4 interleaved, a divisor an expert");
    run(shaped(Q::NVFP4, Q::GGML_Q5_K, 512, 256, Act::Relu2), "nvfp4 relu2, q5k");
    c           = shaped(Q::NVFP4, Q::NVFP4, 448, 256, Act::SwiGlu);
    c.input_pad = 64;
    run(c, "nvfp4 padded");
    run(shaped(Q::GGML_Q4_K, Q::GGML_Q5_K, 768, 512, Act::SwiGlu), "q4k, q5k");
    c              = shaped(Q::GGML_Q4_K, Q::GGML_Q4_K, 512, 256, Act::GeGluTanh);
    c.frag_experts = true;
    run(c, "q4k in fragment order");
    run(shaped(Q::GGML_Q4_K, Q::GGML_Q6_K, 512, 256, Act::SwiGlu), "q4k beside q6k on int8", false);
    run(shaped(Q::GGML_Q3_K, Q::GGML_Q2_K, 768, 512, Act::SwiGlu), "q3k, q2k");
    run(shaped(Q::GGML_Q2_K, Q::GGML_IQ3_S, 512, 256, Act::Relu2), "q2k relu2, iq3s");
    run(shaped(Q::GGML_IQ3_S, Q::GGML_IQ2_XXS, 512, 512, Act::SwiGlu), "iq3s, iq2xxs");
    c                       = shaped(Q::GGML_IQ2_XS, Q::GGML_IQ2_XS, 512, 256, Act::SwiGlu);
    c.config.gate_up_layout = ops::MoeGateUpLayout::Interleaved;
    run(c, "iq2xs interleaved");
    run(shaped(Q::GGML_IQ1_S, Q::GGML_IQ1_M, 768, 256, Act::SwiGlu), "iq1s, iq1m");
    run(shaped(Q::U4_G32_ZP_FP16, Q::U4_G128_ZP_FP16, 768, 512, Act::SwiGlu), "u4 g32, g128");
    run(shaped(Q::U4_G64_ZP_FP16, Q::GGML_IQ2_S, 512, 256, Act::GeGluTanh), "u4 g64, iq2s");
    run(shaped(Q::GGML_IQ2_S, Q::GGML_IQ3_XXS, 768, 256, Act::GeGluTanh), "iq2s, iq3xxs");
    c.frag_experts = true;
    c.gate_up = Q::GGML_IQ3_XXS, c.down = Q::GGML_IQ2_S;
    run(c, "iq3xxs, iq2s in fragment order");
    // The gates and the ups in formats of their own: two launches, the second over the first's.
    c    = shaped(Q::GGML_IQ2_XXS, Q::GGML_IQ3_S, 512, 256, Act::SwiGlu);
    c.up = Q::GGML_IQ2_XS;
    run(c, "iq2xxs, iq2xs halves");
    c              = shaped(Q::GGML_IQ2_S, Q::GGML_IQ4_NL, 768, 192, Act::GeGluTanh);
    c.up           = Q::GGML_IQ3_XXS;
    c.frag_experts = true;
    run(c, "iq2s, iq3xxs halves beside iq4nl on int8", false);
    // Sixteen superblocks in a token, with the other projection reusing its input in place.
    c         = shaped(Q::GGML_Q3_K, Q::GGML_IQ2_S, 4096, 256, Act::SwiGlu);
    c.experts = c.top_k = c.config.top_k = 2;
    c.label                              = "FP16 experts q3k full token, iq2s";
    const ops::ScopedPrefillRoutes profile(true);
    failures += check_case(c, seed, {17, 33});
    return failures;
}

// Rounds of a layer with prompt_a8, each in the workspace its width asks for: the shared expert of
// a round may take a tile that a prompt does not.
int check_prompt_a8_rounds(Case c, std::uint32_t seed) {
    c.hidden        = 2048;
    c.shared_inter  = 4096;
    c.shared_format = QType::NVFP4;
    c.shared_policy = ops::LinearPolicy::A16Only;
    c.label += " rounds beside a shared expert";
    if (filtered_out(c.label)) return 0;
    Layer l             = make_layer(c, seed);
    l.weights.prompt_a8 = true;
    int failures        = 0;
    for (const std::int32_t t : {1, 2, 5, 8, 17, 33, 64}) {
        const auto x = random_bf16(static_cast<std::size_t>(t) * c.hidden, seed + 31, -1.0, 1.0);
        const std::vector<std::uint16_t> residual(x.size());
        try {
            (void)run_op(c, l, x, 0, t, residual);
        } catch (const std::exception& e) {
            std::cerr << c.label << " T=" << t << ": " << e.what() << '\n';
            ++failures;
        }
    }
    return failures;
}

// NVFP4 experts on the FP4 MMA, the activation in two NVFP4 rows (moe_a4x2.cu): every activation
// and both row orders, biases, a divisor per matrix, rows that end inside a CTA's 128, K steps of
// 128 to more than are in flight, and relocated experts.
int check_fp4() {
    Case c;
    c.experts = 16;
    c.top_k = c.config.top_k = 4;
    c.hidden                 = 640;
    c.inter                  = 384;
    c.shared_inter           = 0;
    c.gate_up = c.down = QType::NVFP4;
    c.config.scoring   = ops::MoeScoring::Sigmoid;
    c.router_bias = c.expert_scale = c.expert_bias = c.shared_gate = false;
    c.selection_bias                                               = true;
    c.epilogue                                                     = ops::MoeEpilogue::Store;
    std::uint32_t seed                                             = 400;
    int failures                                                   = 0;
    // The last one-pass row and the first tiled row both cross a complete warp of groups.
    for (int hidden : {4096, 4160}) {
        Case edge    = c;
        edge.label   = "fp4 expert pack H" + std::to_string(hidden);
        edge.experts = edge.top_k = edge.config.top_k = 2;
        edge.hidden                                   = hidden;
        edge.inter                                    = 512;
        edge.config.activation                        = ops::MoeActivation::SwiGlu;
        failures += check_w4a8(edge, 4210U + hidden, {17});
    }
    for (const auto activation : {ops::MoeActivation::SwiGlu, ops::MoeActivation::GeGluTanh,
                                  ops::MoeActivation::Situ, ops::MoeActivation::Relu2}) {
        c.config.activation = activation;
        c.config.alpha      = 0.25F; // Situ's caps, small enough to bind
        c.config.limit      = 0.75F;
        c.label             = "fp4 " + std::to_string(static_cast<int>(activation));
        failures += check_w4a8(c, seed++, {17, 70, 130, 257});
        failures += check_prompt_a8(c, seed++);
        Case hard           = c;
        hard.expert_bias    = true;
        hard.split_divisors = true;
        hard.hidden         = 256;
        hard.inter          = 128;
        if (activation == ops::MoeActivation::SwiGlu) {
            hard.config.gate_up_layout = ops::MoeGateUpLayout::Interleaved;
        }
        hard.label = c.label + " biased, a divisor per matrix";
        failures += check_w4a8(hard, seed++, {17, 96});
        failures += check_relocation(hard, seed++, {1, 2, 5, 8, 24, 40});
        Case half   = c; // both banks end in half a K step, experts begin inside 128 rows
        half.hidden = 704;
        half.inter  = 448;
        half.label  = c.label + " half a step";
        failures += check_w4a8(half, seed++, {17, 130});
        failures += check_relocation(half, seed++, {1, 2, 5, 8, 24, 40});
        if (activation == ops::MoeActivation::Relu2) failures += check_prompt_a8_rounds(c, seed++);
        if (activation == ops::MoeActivation::Situ) {
            // Different counts of 16-value groups in the two quantizer calls.
            Case mixed    = c;
            mixed.hidden  = 2304;
            mixed.inter   = 1152;
            mixed.experts = 4;
            mixed.label += " paired residuals";
            failures += check_w4a8(mixed, 473U, {17, 65});
        }
    }
    return failures;
}

// MXFP4 experts on the tile of 128 slots: the bytes of the tile of 64 at any length of a job, and
// relocated experts.
int check_mx8_wide(const Case& base, std::uint32_t seed) {
    Case c          = base;
    c.expert_policy = ops::LinearPolicy::AllowA8;
    c.label += " wide tile";
    if (filtered_out(c.label)) return 0;
    namespace moe  = ops::detail::moe;
    const Layer l  = make_layer(c, seed);
    const auto set = [](bool wide) { moe::set_mx8_wide_slots(wide ? 0 : 1 << 20); };
    const ops::ScopedPrefillRoutes profile(true);
    int failures = 0;
    for (const std::int32_t t : {17, 70, 257, 1030}) {
        auto x = random_bf16(static_cast<std::size_t>(t) * c.hidden, seed + 31, -1.0, 1.0);
        if (t == 17) {
            // Alternate which lane owns a block's largest magnitude. The last
            // block of a half-step bank can sit next to a padding block.
            for (std::size_t i = 0; i < x.size(); i += 32) {
                const std::size_t begin = i + ((i / 32) & 1) * 16;
                std::fill_n(x.begin() + begin, 16, 0);
            }
        }
        if (t == 257 || t == 1030) {
            // Rotate the only live eight-value part of each group. Some groups are all zeros.
            for (std::size_t i = 0; i < x.size(); i += 32) {
                const auto keep = (i / 32) % 5;
                for (std::size_t j = 0; j < 4; ++j) {
                    if (j != keep) std::fill_n(x.begin() + i + 8 * j, 8, 0);
                }
            }
        }
        const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
        set(false);
        const Run narrow = run_op(c, l, x, 0, t, residual);
        set(true);
        const Run wide = run_op(c, l, x, 0, t, residual);
        if (narrow.out != wide.out) {
            std::cerr << c.label << " T=" << t << ": not the bytes of the tile of 64 slots\n";
            ++failures;
        }
    }
    failures += check_w4a8(c, seed + 1, {17, 130});
    failures += check_relocation(c, seed + 2, {1, 2, 5, 8, 24, 40});
    moe::set_mx8_wide_slots(moe::kMoeMx8WideSlots);
    return failures;
}

int main(int argc, char** argv) {
    const std::string part = argc == 3 && std::string_view(argv[1]) == "--part" ? argv[2] : "";
    if (argc != 1 && part != "random0" && part != "random1" && part != "random2" &&
        part != "layers" && part != "mx8" && part != "fp4" && part != "fp16" && part != "int8" &&
        part != "streams" && part != "halves" && part != "cache") {
        std::cerr
            << "usage: ninferno_moe_test "
               "[--part random0|random1|random2|layers|mx8|fp4|fp16|int8|streams|halves|cache]\n";
        return 2;
    }
    if (part == "fp4") {
        // The FP4 MMA: sm_120a family builds only.
        if (!ops::detail::kNativeNvfp4) {
            std::cout << "no FP4 MMA in this build; skipping fp4\n";
            return 77;
        }
        if (!cuda_available()) return 77;
        int failures = 0;
        try {
            failures += check_fp4();
        } catch (const std::exception& e) {
            std::cerr << "fp4: " << e.what() << '\n';
            ++failures;
        }
        if (!filter_matched(part)) return 1;
        if (failures != 0) {
            std::cerr << "moe fp4: " << failures << " failure(s)\n";
            return 1;
        }
        std::cout << "moe fp4: OK\n";
        return 0;
    }
    if (part == "fp16") {
        if (!cuda_available()) return 77;
        int failures = 0;
        try {
            failures += check_fp16();
        } catch (const std::exception& e) {
            std::cerr << "fp16: " << e.what() << '\n';
            ++failures;
        }
        if (!filter_matched(part)) return 1;
        if (failures != 0) {
            std::cerr << "moe fp16: " << failures << " failure(s)\n";
            return 1;
        }
        std::cout << "moe fp16: OK\n";
        return 0;
    }
    if (part == "halves") {
        if (!cuda_available()) return 77;
        int failures = 0;
        try {
            failures += check_halves();
        } catch (const std::exception& e) {
            std::cerr << "halves: " << e.what() << '\n';
            ++failures;
        }
        if (!filter_matched(part)) return 1;
        if (failures != 0) {
            std::cerr << "moe halves: " << failures << " failure(s)\n";
            return 1;
        }
        std::cout << "moe halves: OK\n";
        return 0;
    }
    if (part == "cache") {
        if (!cuda_available()) return 77;
        int failures = 0;
        try {
            failures += check_cache_prestage();
            failures += check_prestaged_tables();
        } catch (const std::exception& e) {
            std::cerr << "cache: " << e.what() << '\n';
            ++failures;
        }
        if (!filter_matched(part)) return 1;
        if (failures != 0) {
            std::cerr << "moe cache: " << failures << " failure(s)\n";
            return 1;
        }
        std::cout << "moe cache: OK\n";
        return 0;
    }
    if (part == "streams") {
        // Two layers' calls in flight on two streams at once (#882). Under a case filter it runs
        // when the filter matches one of its two labels, and fails as any part without a
        // matching case does otherwise.
        if (!cuda_available()) return 77;
        int failures = 0;
        try {
            failures += check_concurrent_streams();
        } catch (const std::exception& e) {
            std::cerr << "streams: " << e.what() << '\n';
            ++failures;
        }
        if (!filter_matched(part)) return 1;
        if (failures != 0) {
            std::cerr << "moe streams: " << failures << " failure(s)\n";
            return 1;
        }
        std::cout << "moe streams: OK\n";
        return 0;
    }
    // int8: random0 with the MXFP4 banks on the int8 W4A8, which sm_120a builds otherwise leave
    // for the block-scaled MMA.
    if (part == "int8") ops::detail::moe::set_mx8(false);
#ifndef NINFERNO_WITHOUT_NVFP4
    g_mx8 = part != "int8";
#endif
    const std::string share = part == "int8" ? "random0" : part;
    if (part == "mx8") {
        // MXFP4 banks on the block-scaled MMA: sm_120a family builds only.
#ifdef NINFERNO_WITHOUT_NVFP4
        std::cout << "no block-scaled MMA in this build; skipping mx8\n";
        return 77;
#else
        if (!cuda_available()) return 77;
        ops::detail::moe::set_mx8(true);
        g_mx8        = true;
        int failures = 0;
        try {
            failures += check_w4a8(oss_like(), 111U, {17, 70, 130, 256, 257});
            failures += check_w4a8(oss_like(), 118U, {33, 200, 300});
            failures += check_mx8_wide(oss_like(), 126U);
            Case half   = oss_like(); // both banks end in half a K step, rows inside a CTA's 128
            half.hidden = 704;
            half.inter  = 448;
            half.label += " half a step";
            failures += check_mx8_wide(half, 130U);
        } catch (const std::exception& e) {
            std::cerr << "mx8: " << e.what() << '\n';
            ++failures;
        }
        if (!filter_matched(part)) return 1;
        if (failures != 0) {
            std::cerr << "moe mx8: " << failures << " failure(s)\n";
            return 1;
        }
        std::cout << "moe mx8: OK\n";
        return 0;
#endif
    }
    const auto runs = [&](std::string_view s) { return share.empty() || share == s; };
    if (!cuda_available()) {
        std::cout << "CUDA unavailable; skipping moe test\n";
        return 77;
    }
    int failures = 0;
    std::mt19937 rng(20260925U);
    try {
        if (runs("layers") && !filtering()) failures += check_cpu_merge_packets();
        if (runs("layers")) failures += check_expected_bytes();
        if (runs("layers")) failures += check_told_bytes();
        if (runs("layers")) {
            // Partial CTA, decode, and both sides of the 96-CTA boundary.
            // Cross it once by adding a token and once by adding eight columns.
            for (const auto& [tokens, hidden] : {std::pair{3, 520},
                                                 {1, 2048},
                                                 {4, 2048},
                                                 {5, 2048},
                                                 {16, 2816},
                                                 {17, 2816},
                                                 {24, 2048},
                                                 {24, 2056}}) {
                failures += check_combine_order(tokens, hidden);
            }
        }
        if (runs("layers")) failures += check_projected_selection();
        if (runs("layers")) failures += check_short_plan();
        if (runs("layers")) {
            for (int h : {512, 2048, 2304}) failures += check_router_route(h);
        }
        if (runs("layers")) failures += check_volta_packets();
        if (runs("layers")) failures += check_shared_gate();
        // 1. Random geometries in every expert format.
        const QType formats[] = {QType::MXFP4, QType::NVFP4, QType::BF16, QType::FP8_E4M3FN_ROW_BF16,
                                 QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::Q6_G64_FP16,
                                 QType::Q8_G32_FP16, QType::FP8_E4M3FN_ROW_F32,
                                 QType::U4_G128_ZP_FP16, QType::U4_G32_ZP_FP16,
                                 QType::U4_G64_ZP_FP16, QType::GGML_Q4_K, QType::GGML_Q5_K,
                                 QType::GGML_Q6_K, QType::GGML_Q3_K, QType::GGML_Q2_K,
                                 QType::GGML_IQ4_XS, QType::GGML_IQ3_XXS, QType::GGML_IQ3_S,
                                 QType::GGML_Q4_0, QType::GGML_Q4_1, QType::GGML_Q5_0,
                                 QType::GGML_Q5_1, QType::GGML_IQ4_NL, QType::GGML_IQ2_XXS,
                                 QType::GGML_IQ2_XS, QType::GGML_IQ2_S, QType::GGML_IQ1_S,
                                 QType::GGML_IQ1_M, QType::GGML_TQ1_0, QType::GGML_TQ2_0,
                                 QType::GGML_Q1_0, QType::GGML_Q2_0};
        int index = 0;
        for (const QType q : formats) {
            for (int rep = 0; rep < 3; ++rep, ++index) {
                Case c;
                const bool nv = q == QType::NVFP4;
                c.experts = nv ? 2 * static_cast<std::int32_t>(1 + rng() % 8)
                               : static_cast<std::int32_t>(1 + rng() % 40);
                c.top_k  = static_cast<std::int32_t>(1 + rng() % std::min(c.experts, 8));
                // NVFP4: K % 64 and whole 128-row tiles per plane (E even, H % 64, 2F % 64).
                // U4: K (H for gate/up, F for down) in whole groups (32, 64 or 128 values).
                // ggml formats: whole 256-value superblocks; the 32-value block formats' F any
                // whole blocks (a down K that ends in a part 128-value step).
                const auto u4 = static_cast<std::int32_t>(u4_zp_group(q));
                const bool kq = is_ggml_block(q);
                const bool b32 = kq && ggml_block_values(q) == 32;
                c.hidden = nv   ? 64 * static_cast<std::int32_t>(1 + rng() % 5)
                           : u4 ? u4 * static_cast<std::int32_t>(1 + rng() % (384 / u4))
                           : kq ? 256 * static_cast<std::int32_t>(1 + rng() % 2)
                                : 32 * static_cast<std::int32_t>(1 + rng() % 10);
                c.inter  = nv   ? 64 * static_cast<std::int32_t>(1 + rng() % 4)
                           : u4 ? u4 * static_cast<std::int32_t>(1 + rng() % (384 / u4))
                           : b32 ? 32 * static_cast<std::int32_t>(1 + rng() % 16)
                           : kq ? 256 * static_cast<std::int32_t>(1 + rng() % 2)
                                : 32 * static_cast<std::int32_t>(1 + rng() % 8);
                c.shared_inter = rep == 1 ? 64 * static_cast<std::int32_t>(1 + rng() % 3) : 0;
                c.gate_up = q;
                c.down    = q;
                c.config.top_k    = c.top_k;
                c.config.scoring  = rep == 2 ? ops::MoeScoring::Sigmoid : ops::MoeScoring::Softmax;
                c.config.renormalize = rep != 2 || (rng() & 1U);
                c.config.routed_scale = rep == 2 ? 2.5F : 1.0F;
                c.config.activation = static_cast<ops::MoeActivation>((index / 3 + rep) % 4);
                if (c.shared_inter > 0) c.config.activation = ops::MoeActivation::SwiGlu;
                c.config.gate_up_layout = (index % 2) ? ops::MoeGateUpLayout::Interleaved
                                                      : ops::MoeGateUpLayout::Concatenated;
                c.router_bias    = (index % 3) == 0;
                c.selection_bias = rep == 2;
                c.expert_scale   = (index % 4) == 1;
                c.expert_bias    = (index % 2) == 0;
                c.shared_gate    = c.shared_inter > 0 && (rng() & 1U);
                c.epilogue = (index % 2) ? ops::MoeEpilogue::AddResidual : ops::MoeEpilogue::Store;
                c.label = std::string(qname(q)) + " E" + std::to_string(c.experts) + " k" +
                          std::to_string(c.top_k) + " H" + std::to_string(c.hidden) + " F" +
                          std::to_string(c.inter) + (c.shared_inter ? " shared" + std::to_string(c.shared_inter) : "") +
                          " act" + std::to_string(static_cast<int>(c.config.activation)) +
                          (c.config.scoring == ops::MoeScoring::Sigmoid ? " sigmoid" : " softmax") +
                          (c.config.gate_up_layout == ops::MoeGateUpLayout::Interleaved ? " interleaved" : "");
                if (runs("random" + std::to_string(index / 3 % 3))) {
                    failures += check_case(c, 1000U + static_cast<std::uint32_t>(index),
                                           {1, 3, 16, 40, 130});
                }
            }
        }
        if (runs("layers")) {
            failures += check_q20_short(2048, 128, false);
            failures += check_q20_short(2560, 128, true);
            failures += check_q20_short(3072, 128, false);
            failures += check_q20_short(512, 512, false);
            failures += check_q20_short(512, 640, true);
            failures += check_q20_short(512, 768, false);
            failures += check_q20_short(2560, 640, true);
            failures += check_sixteens(oss_like(), 86U);
            Case half_down  = oss_like(); // five steps of Down for its four warps
            half_down.inter = 640;
            failures += check_sixteens(half_down, 87U);
            failures += check_nvfp4_down_shift(448, 2, false);
            failures += check_expert_filter();
            failures += check_nvfp4_down_shift(512, 2, true);
            failures += check_nvfp4_down_shift(576, 2, false);
            failures += check_nvfp4_down_shift(640, 2, true);
            failures += check_nvfp4_down_shift(704, 2, true);
            failures += check_nvfp4_down_shift(768, 2, false);
            failures += check_nvfp4_down_shift(832, 2, false);
            failures += check_nvfp4_down_shift(704, 2, true, true);
            failures += check_nvfp4_down_shift(704, 1, false);
            // The step tile with the packed signs, every stage of it, under both divisor layouts.
            // The two-subtile control always uses the ordinary NVFP4 decoder.
            failures += check_nvfp4_down_shift(1152, 1, true, false, 2304);
            failures += check_nvfp4_down_shift(1152, 0, true, false, 2048);
            failures += check_nvfp4_down_shift(1024, 0, false, true);
            // 2. Shipped-class geometries (oss_like, qwen3_like) on the default routes.
            failures += check_padded_input();
            // 1b. A gate/up bank zero-padded past H (Nemotron-H's padded GGUF: H 2688, K 2816): the
            //     Op widens x with zeros, at decode (R8 and A16) and prefill widths.
            for (const QType q : {QType::GGML_IQ3_XXS, QType::GGML_Q4_K, QType::BF16}) {
                for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
                    Case c;
                    c.experts      = 16;
                    c.top_k        = 4;
                    c.hidden       = 320;
                    c.input_pad    = 192;
                    c.inter        = 256;
                    c.shared_inter = 64;
                    c.gate_up = c.down    = q;
                    c.expert_policy       = policy;
                    c.config.top_k        = c.top_k;
                    c.config.scoring      = ops::MoeScoring::Sigmoid;
                    c.config.routed_scale = 2.5F;
                    c.config.activation   = ops::MoeActivation::Relu2;
                    c.router_bias         = false;
                    c.selection_bias      = true;
                    c.expert_scale        = false;
                    c.expert_bias         = false;
                    c.shared_gate         = false;
                    c.epilogue            = ops::MoeEpilogue::AddResidual;
                    c.label               = std::string("padded K ") + qname(q) +
                              (policy == ops::LinearPolicy::AllowA8 ? " a8" : " a16") +
                              " H320 K512";
                    failures += check_case(c, 90U, {1, 2, 4, 16, 40, 130});
                }
            }
            failures += check_case(inkling2_like(), 79U, {1, 2, 4, 8, 17, 200});
            failures += check_case(inkling2_capped(), 80U, {1, 4, 17});
            {
                const Case c = oss_like();
                failures += check_case(c, 77U, {1, 4, 17, 200});
                failures += check_invariance(c, 78U);
                {
                    const ops::ScopedInvariantRoutes invariant(true);
                    failures += check_case(c, 77U, {1, 9, 40, 300});
                }
                failures += check_invariant_profile(c, 78U);
            }
            {
                const Case c = qwen3_like();
                failures += check_case(c, 79U, {1, 8, 64, 300});
                failures += check_invariance(c, 80U);
                {
                    const ops::ScopedInvariantRoutes invariant(true);
                    failures += check_case(c, 79U, {1, 9, 40, 300});
                }
                failures += check_invariant_profile(c, 80U);
            }
            {
                Case c;
                c.label          = "shared-expert q4/q6 E64 k6";
                c.experts        = 64;
                c.top_k          = 6;
                c.hidden         = 256;
                c.inter          = 96;
                c.shared_inter   = 128;
                c.gate_up        = QType::Q4_G64_FP16;
                c.down           = QType::Q6_G64_FP16;
                c.config.top_k   = 6;
                c.router_bias    = false;
                c.selection_bias = false;
                c.expert_scale   = true;
                c.expert_bias    = false;
                c.shared_gate    = true;
                c.epilogue       = ops::MoeEpilogue::Store;
                failures += check_case(c, 81U, {1, 2, 33});
                failures += check_invariance(c, 82U);
                failures += check_invariant_profile(c, 82U);
                // The groupwise banks relocate too (moe_expert_plane_bytes): G64 codes with and
                // without a high plane, and Q8_G32 (a GGUF's Q8_0 experts, the default recipe's
                // q8).
                failures += check_relocation(c, 84U, {1, 2, 33});
                Case g8    = c;
                g8.label   = "shared-expert q8/q5 E64 k6";
                g8.gate_up = QType::Q8_G32_FP16;
                g8.down    = QType::Q5_G64_FP16;
                failures += check_relocation(g8, 85U, {1, 2, 33});
                // The shared gate and up rows in two formats (ISTA-DASLab's Qwen3.8-Flash-Next).
                for (const auto& [gate, up, policy] :
                     {std::tuple{QType::GGML_IQ4_XS, QType::GGML_Q2_0, ops::LinearPolicy::AllowA8},
                      std::tuple{QType::GGML_Q3_K, QType::GGML_IQ4_XS, ops::LinearPolicy::A16Only},
                      std::tuple{QType::Q8_G32_FP16, QType::BF16, ops::LinearPolicy::AllowA8}}) {
                    Case two  = c;
                    two.label = std::string("shared expert gate ") + qname(gate) + " up " +
                                qname(up) + " E64 k6";
                    two.shared_inter     = 256;
                    two.shared_format    = gate;
                    two.shared_up_format = up;
                    two.shared_policy    = policy;
                    failures += check_case(two, 86U, {1, 2, 4, 17, 40, 300});
                    failures += check_invariance(two, 87U);
                    failures += check_invariant_profile(two, 87U);
                }
            }
            // 2a. Nemotron-H's layer class: relu^2 experts (Q4_0 / Q5_0, F of whole 32-value blocks
            //     but not whole 128-value steps), sigmoid routing with a selection bias, routed
            //     scale 2.5, and a relu^2 Q8 shared expert under A16 and under A8 (R8 at decode,
            //     W4A8 from 17 tokens).
            for (const auto& [format, policy] :
                 {std::pair{QType::GGML_Q4_0, ops::LinearPolicy::A16Only},
                  std::pair{QType::GGML_Q5_0, ops::LinearPolicy::AllowA8}}) {
                Case c;
                c.label = std::string("nemotron-like relu2 ") + qname(format) +
                          (policy == ops::LinearPolicy::AllowA8 ? " shared A8" : " shared A16");
                c.experts      = 32;
                c.top_k        = 6;
                c.hidden       = 256;
                c.inter        = 224;
                c.shared_inter = 384;
                c.gate_up = c.down    = format;
                c.config.top_k        = 6;
                c.config.scoring      = ops::MoeScoring::Sigmoid;
                c.config.routed_scale = 2.5F;
                c.config.activation   = ops::MoeActivation::Relu2;
                c.shared_policy       = policy;
                c.router_bias         = false;
                c.selection_bias      = true;
                c.expert_scale        = false;
                c.expert_bias         = false;
                c.shared_gate         = false;
                c.epilogue            = ops::MoeEpilogue::Store;
                failures += check_case(c, 95U, {1, 2, 4, 17, 40});
                failures += check_invariance(c, 96U);
            }
            // The first four widths beyond the four-slot boundary all
            // use the same eight-slot launch. Fill every expert and
            // check the first and last tail sums against the FP64 oracle.
            {
                Case c{};
                c.label         = "IQ2_S fragment gate/up";
                c.hidden        = 2048;
                c.inter         = 512;
                c.experts       = 8;
                c.top_k         = 8;
                c.config.top_k  = 8;
                c.gate_up       = QType::GGML_IQ2_S;
                c.down          = QType::GGML_IQ3_XXS;
                c.frag_experts  = true;
                c.expert_policy = ops::LinearPolicy::AllowA8;
                c.expert_bias   = true;
                c.epilogue      = ops::MoeEpilogue::Store;
                failures += check_case(c, 159U, {4, 5, 6, 7, 8});
                // Relocation does not accept expert biases. More than
                // twelve experts exercise eviction in the cache fixture.
                c.experts     = 32;
                c.expert_bias = false;
                // The repeated hit probe needs a working set that fits all 12 slots.
                failures += check_relocation(c, 160U, {1, 4, 5, 8, 24});
            }
            // Every expert receives every token, exercising all six tail
            // slots. Include the split-warp boundary and both sides of
            // the eight-block shared limit on a 100 KiB SM.
            for (const int h : {1536, 1792, 2048, 2304, 2560, 3072}) {
                Case c{};
                c.label         = "IQ2 shared tail XS H" + std::to_string(h);
                c.hidden        = h;
                c.inter         = h == 2304 ? 768 : h == 2048 ? 512 : 256;
                c.experts       = 8;
                c.top_k         = 8;
                c.config.top_k  = 8;
                c.gate_up       = QType::GGML_IQ2_XS;
                c.down          = QType::GGML_IQ2_XS;
                c.expert_policy = ops::LinearPolicy::AllowA8;
                c.epilogue      = ops::MoeEpilogue::Store;
                failures += check_case(c, 207U, {4, 5, 6, 7, 8});
                if (h == 2048) {
                    c.label += " sparse";
                    c.experts               = 32;
                    c.expert_bias           = true;
                    c.config.gate_up_layout = ops::MoeGateUpLayout::Interleaved;
                    failures += check_case(c, 208U, {5, 8, 9});
                }
            }
            // 2a'. Published NVFP4 experts of a divisor each whose rows end inside a 128-row scale
            //      tile (nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4: 1856-row up matrices
            //      of 80 distinct divisors): relu^2 up and SwiGLU gate, up: 192 rows each, down
            //      320 per expert; a tile spans two experts, each row divided by its own word.
            for (const auto activation : {ops::MoeActivation::Relu2, ops::MoeActivation::SwiGlu}) {
                for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
                    Case c;
                    const bool relu = activation == ops::MoeActivation::Relu2;
                    c.label = std::string("split divisors nvfp4 ") + (relu ? "relu2" : "swiglu") +
                              (policy == ops::LinearPolicy::AllowA8 ? " A8" : " A16");
                    c.experts      = 8;
                    c.top_k        = 4;
                    c.hidden       = 320;
                    c.inter        = 192;
                    c.shared_inter = 0;
                    c.gate_up = c.down    = QType::NVFP4;
                    c.split_divisors      = true;
                    c.expert_policy       = policy;
                    c.config.top_k        = c.top_k;
                    c.config.scoring      = relu ? ops::MoeScoring::Sigmoid : ops::MoeScoring::Softmax;
                    c.config.routed_scale = relu ? 2.5F : 1.0F;
                    c.config.activation   = activation;
                    c.router_bias         = false;
                    c.selection_bias      = relu;
                    c.expert_scale        = false;
                    c.expert_bias         = false;
                    c.shared_gate         = false;
                    c.epilogue            = ops::MoeEpilogue::Store;
                    failures += check_case(c, 97U, {1, 2, 4, 17, 40, 130});
                }
            }
            // The expert offload's tables over such banks: an expert moves, its divisors stay the
            // bank's. One that ends inside a scale tile of 128 rows (relu2: up 192, down 320)
            // has its scales laid out in tiles of its own.
            for (const auto activation : {ops::MoeActivation::Situ, ops::MoeActivation::SwiGlu,
                                          ops::MoeActivation::Relu2}) {
                Case c;
                const bool situ = activation == ops::MoeActivation::Situ;
                const bool ends = activation == ops::MoeActivation::Relu2;
                c.label         = std::string("offload nvfp4 ") + (situ   ? "situ"
                                                                   : ends ? "relu2, shared tiles"
                                                                          : "swiglu");
                c.experts       = 16;
                c.top_k         = 4;
                c.hidden        = 256;
                c.inter         = 128;
                c.shared_inter  = 0;
                c.gate_up = c.down    = QType::NVFP4;
                c.split_divisors      = true;
                c.config.top_k        = c.top_k;
                c.config.scoring      = ops::MoeScoring::Sigmoid;
                c.config.routed_scale = 2.0F;
                c.config.activation   = activation;
                if (situ) {
                    c.config.alpha = 2.0F;
                    c.config.limit = 4.0F;
                }
                c.router_bias    = false;
                c.selection_bias = true;
                c.expert_scale   = false;
                c.expert_bias    = false;
                c.shared_gate    = false;
                c.epilogue       = ops::MoeEpilogue::Store;
                if (ends) {
                    c.hidden = 320; // and the down matrices' experts end inside a tile too
                    c.inter  = 192;
                }
                failures += check_relocation(c,
                                             situ   ? 98U
                                             : ends ? 100U
                                                    : 99U,
                                             {1, 2, 5, 8, 24, 40});
                if (ends) { failures += check_own_scale_tiles(); }
            }
            // Experts with biases, which stay the bank's (gpt-oss's shape and formats, and one of
            // each kernel that adds them).
            {
                Case oss         = oss_like();
                oss.hidden       = 512;
                oss.router_bias  = true;
                std::uint32_t at = 200;
                for (const auto& [gate_up, down] : {std::pair{QType::MXFP4, QType::MXFP4},
                                                    {QType::GGML_Q4_K, QType::GGML_Q6_K},
                                                    {QType::GGML_IQ3_XXS, QType::GGML_IQ3_S},
                                                    {QType::GGML_IQ2_XS, QType::GGML_IQ2_S},
                                                    {QType::GGML_Q2_0, QType::GGML_Q2_0},
                                                    {QType::NVFP4, QType::NVFP4},
                                                    {QType::BF16, QType::BF16}}) {
                    oss.label   = std::string("offload biased ") + qname(gate_up);
                    oss.gate_up = gate_up;
                    oss.down    = down;
                    failures += check_relocation(oss, at++, {1, 2, 5, 8, 24, 40});
                }
            }
            {
                Weight ends;
                ends.qtype           = QType::NVFP4;
                ends.n               = 8 * 200;
                ends.k               = 320;
                ends.padded_shape[0] = ends.n;
                ends.padded_shape[1] = ends.k;
                ends.scales          = &ends; // never read
                bool refused         = false;
                try {
                    (void)ops::moe_expert_plane_bytes(ends, 8);
                } catch (const std::invalid_argument&) { refused = true; }
                if (!refused) {
                    std::cerr << "nvfp4: an expert of 200 rows moved alone\n";
                    ++failures;
                }
            }
            // The one-subtile plan takes a GateUp call of whole K steps and row tiles on a kernel
            // of its own (moe_step_tile.cuh). K 2304 and 2816 leave six and two of the eight warps
            // a step short.
            // Compare with the generic split-K path and the FP64 reference.
            for (const auto& [gate, k] : {std::pair{QType::GGML_IQ3_XXS, 2048},
                                          {QType::GGML_IQ3_XXS, 2304},
                                          {QType::GGML_IQ3_XXS, 2816},
                                          {QType::GGML_IQ3_XXS, 3072},
                                          {QType::GGML_IQ3_XXS, 4096},
                                          {QType::GGML_IQ3_S, 2048},
                                          {QType::GGML_IQ3_S, 2816},
                                          {QType::GGML_IQ3_S, 3072},
                                          {QType::GGML_IQ3_S, 4096},
                                          {QType::GGML_IQ2_S, 2048},
                                          {QType::GGML_IQ2_S, 2816},
                                          {QType::GGML_IQ2_S, 4096},
                                          {QType::GGML_IQ2_XS, 2048},
                                          {QType::GGML_IQ2_XS, 2816},
                                          {QType::GGML_IQ4_XS, 2048},
                                          {QType::GGML_IQ4_XS, 2816},
                                          {QType::GGML_Q4_K, 2048},
                                          {QType::GGML_Q4_K, 2816},
                                          {QType::GGML_Q4_K, 4096},
                                          {QType::NVFP4, 2048},
                                          {QType::NVFP4, 2816}}) {
                Case c{};
                c.label   = "step gate " + std::string(qname(gate)) + " K" + std::to_string(k);
                c.hidden  = k;
                c.inter   = k == 2048 ? 512 : 256;
                c.experts = 4;
                c.top_k = c.config.top_k = 2;
                c.gate_up                = gate;
                c.down                   = QType::GGML_Q4_K;
                c.frag_experts =
                    k <= 2304 && (gate == QType::GGML_IQ3_XXS || gate == QType::GGML_IQ2_S ||
                                  gate == QType::GGML_Q4_K);
                // Cover interleaved rows and bias inside the joined decoder's domain.
                c.expert_bias = k == 4096 || (gate == QType::GGML_IQ3_S && k == 3072);
                c.config.activation =
                    c.expert_bias ? ops::MoeActivation::GeGluTanh : ops::MoeActivation::SwiGlu;
                if (k == 2304) {
                    c.config.activation = ops::MoeActivation::Situ;
                    c.config.alpha      = 4.0F;
                    c.config.limit      = 25.0F;
                }
                c.config.gate_up_layout = c.expert_bias ? ops::MoeGateUpLayout::Interleaved
                                                        : ops::MoeGateUpLayout::Concatenated;
                c.epilogue              = ops::MoeEpilogue::Store;
                {
                    const ops::ScopedInvariantRoutes invariant(true);
                    failures += check_iq3_block(c, 759U);
                    if (gate == QType::GGML_IQ3_XXS && k == 2304) {
                        // Both experts get all eight slots at T=8. The helper warps
                        // own just Up, at an offset of one instead of F rows.
                        Case strided = c;
                        strided.label += " interleaved";
                        strided.experts               = 2;
                        strided.expert_bias           = true;
                        strided.config.gate_up_layout = ops::MoeGateUpLayout::Interleaved;
                        failures += check_iq3_block(strided, 9217U);
                    }
                }
                // The relocation fixture fills all twelve device-cache slots.
                c.experts = 64;
                c.top_k = c.config.top_k = 4;
                failures +=
                    check_relocation(c, 761U, {1, 8, 17}, "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16");
            }
            // Exercise every column of the IQ2_S tile and both halves of each 256-value block.
            // Six K steps leave the last two warps idle. Compare the whole block against the
            // two-subtile decoder at the same K order and the FP64 reference.
            for (const bool fragment : {false, true}) {
                Case c{};
                c.label   = fragment ? "IQ2_S paired bytes frag" : "IQ2_S paired bytes plain";
                c.hidden  = 768;
                c.inter   = 512;
                c.experts = 2;
                c.top_k = c.config.top_k = 2;
                c.gate_up = c.down = QType::GGML_IQ2_S;
                c.frag_experts     = fragment;
                c.expert_bias      = true;
                c.epilogue         = ops::MoeEpilogue::Store;
                const ops::ScopedInvariantRoutes invariant(true);
                failures += check_iq3_block(c, 5731U, "rmma.m1.n1.w1x8|rmma.m1.n1.w1x4|a16");
                c.hidden = 1024;
                c.label += " full";
                failures += check_iq3_block(c, 5735U, "rmma.m1.n1.w1x8|rmma.m1.n1.w1x4|a16");
                if (fragment) {
                    // Same K=512 weights on a row-parallel schedule instead of split K.
                    // Two experts, both selected, fill every slot of the tile at T=8.
                    Case short_down = c;
                    short_down.label += " short down";
                    failures += check_iq3_block(short_down, 5741U);
                    short_down.experts = 64; // more than the twelve slots of the device cache
                    failures += check_relocation(short_down, 5743U, {1, 3, 4, 8, 17},
                                                 "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16");
                }
                c.config.activation = ops::MoeActivation::Relu2;
                c.label += " up";
                failures += check_iq3_block(c, 5737U, "rmma.m1.n1.w1x8|rmma.m1.n1.w1x8|a16");
            }

            // The same kernel as a non-gated expert's Up: compare with the generic two-subtile path
            // and the FP64 oracle. The padded input (Nemotron's 2688 + 128) has a partial
            // eight-warp iteration. Only the activation's 128 added columns are zero.
            for (const QType up :
                 {QType::GGML_IQ3_XXS, QType::GGML_IQ3_S, QType::GGML_IQ2_S, QType::GGML_IQ2_XS,
                  QType::GGML_IQ4_XS, QType::GGML_Q4_K, QType::NVFP4}) {
                for (const bool padded : {false, true}) {
                    Case c{};
                    c.label =
                        "step up " + std::string(qname(up)) + (padded ? " padded" : " biased");
                    c.hidden    = padded ? 2688 : 2048;
                    c.input_pad = padded ? 128 : 0;
                    c.inter     = 256;
                    c.experts   = 4;
                    c.top_k = c.config.top_k = 2;
                    c.gate_up                = up;
                    c.down                   = QType::GGML_Q4_K;
                    c.frag_experts           = padded && up == QType::GGML_IQ3_XXS;
                    c.expert_bias            = !padded;
                    c.config.activation      = ops::MoeActivation::Relu2;
                    c.epilogue               = ops::MoeEpilogue::Store;
                    {
                        const ops::ScopedInvariantRoutes invariant(true);
                        failures += check_iq3_block(c, 4511U);
                    }
                    if (padded) {
                        c.experts = 64;
                        c.top_k = c.config.top_k = 4;
                        failures += check_relocation(c, 4513U, {1, 8, 17},
                                                     "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16");
                    }
                }
            }
            // The same kernel as Down with K split over four warps (F 512) and eight (F 2048).
            // IQ4_NL also ends in a half step (Gemma 4's 704, Nemotron's 1856).
            for (const auto& [down, f] : {std::pair{QType::GGML_IQ4_NL, 704},
                                          {QType::GGML_IQ4_NL, 1856},
                                          {QType::GGML_IQ4_NL, 512},
                                          {QType::GGML_IQ3_S, 512},
                                          {QType::GGML_IQ3_S, 2048},
                                          {QType::GGML_IQ3_XXS, 512},
                                          {QType::GGML_IQ2_S, 512},
                                          {QType::GGML_IQ2_XS, 512},
                                          {QType::GGML_IQ2_XXS, 512},
                                          {QType::GGML_IQ1_M, 512},
                                          {QType::GGML_IQ4_XS, 512},
                                          {QType::GGML_IQ4_XS, 768},
                                          {QType::GGML_Q4_K, 512},
                                          {QType::GGML_Q4_K, 2048},
                                          {QType::GGML_Q5_K, 512},
                                          {QType::GGML_Q6_K, 512},
                                          {QType::GGML_Q3_K, 512},
                                          {QType::GGML_Q4_0, 704},
                                          {QType::MXFP4, 512},
                                          {QType::NVFP4, 512},
                                          {QType::NVFP4, 2048}}) {
                Case c{};
                c.label   = "step down " + std::string(qname(down)) + " F" + std::to_string(f);
                c.hidden  = 512;
                c.inter   = f;
                c.experts = 4;
                c.top_k = c.config.top_k = 2;
                c.gate_up                = QType::GGML_Q4_K;
                c.down                   = down;
                c.frag_experts           = f == 512 && down == QType::GGML_IQ2_S;
                c.expert_bias            = f == 704;
                c.epilogue               = ops::MoeEpilogue::Store;
                {
                    const ops::ScopedInvariantRoutes invariant(true);
                    failures += check_iq3_block(c, 5023U,
                                                f < 1024 ? "rmma.m1.n1.w1x4|rmma.m1.n1.w1x4|a16"
                                                         : "rmma.m1.n1.w1x4|rmma.m1.n1.w1x8|a16");
                }
                if (down == QType::GGML_IQ4_NL && f == 704) {
                    // The speed schedule keeps an unsplit K. Match its own generic
                    // two-subtile fallback and the CPU reference, then move the bank.
                    Case rows            = c;
                    rows.label           = "IQ4_NL row Down F704";
                    constexpr auto kRows = "rmma.m1.n1.w1x4|rmma.m1.n1.w4x1|a16";
                    failures += check_iq3_block(rows, 8261U, kRows);
                    rows.experts = 64;
                    rows.top_k = rows.config.top_k = 4;
                    rows.epilogue                  = ops::MoeEpilogue::AddResidual;
                    failures += check_relocation(rows, 8263U, {1, 3, 4, 8, 17}, kRows);
                }
                c.experts = 64;
                c.top_k = c.config.top_k = 4;
                failures += check_relocation(c, 5029U, {1, 8, 17},
                                             f < 1024 ? "rmma.m1.n1.w1x4|rmma.m1.n1.w1x4|a16"
                                                      : "rmma.m1.n1.w1x4|rmma.m1.n1.w1x8|a16");
            }
            // IQ2_XXS Down at K512. Keep the two K orders separate. Each plan is
            // compared with its own generic two-subtile fallback and the CPU reference.
            for (const auto* plan :
                 {"rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16", "rmma.m1.n1.w1x8|rmma.m1.n1.w1x4|a16"}) {
                Case c{};
                c.label   = std::string("IQ2_XXS short Down ") + plan;
                c.hidden  = 2048;
                c.inter   = 512;
                c.experts = 2;
                c.top_k = c.config.top_k = 2;
                c.gate_up                = QType::GGML_IQ1_S;
                c.down                   = QType::GGML_IQ2_XXS;
                c.expert_bias            = true;
                c.epilogue               = ops::MoeEpilogue::Store;
                failures += check_iq3_block(c, 6127U, plan);
                c.experts = 64;
                c.top_k = c.config.top_k = 4;
                c.epilogue               = ops::MoeEpilogue::AddResidual;
                failures += check_relocation(c, 6129U, {1, 3, 4, 8, 17}, plan);
            }
            // IQ3_XXS down. The parity bit supplies the fourth sign
            // of each odd lane. Cover activation tails, jobs and expert bias.
            for (const int width : {256, 512, 768}) {
                Case c{};
                c.label         = "IQ3_XXS down F" + std::to_string(width);
                c.hidden        = 2048;
                c.inter         = width;
                c.experts       = 16;
                c.top_k         = 8;
                c.config.top_k  = 8;
                c.gate_up       = QType::GGML_IQ2_S;
                c.down          = QType::GGML_IQ3_XXS;
                c.expert_policy = ops::LinearPolicy::AllowA8;
                c.expert_bias   = width != 512;
                c.epilogue      = ops::MoeEpilogue::Store;
                failures += check_case(c, 1913U, {1, 4, 8, 12, 24});
                failures += check_iq3_block(c, 539U);
                if (width == 512) {
                    c.experts = 64;
                    c.hidden  = 1024;
                    c.top_k = c.config.top_k = 4;
                    failures += check_relocation(c, 541U, {1, 5, 17},
                                                 "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16");
                }
            }
            // 2b. The int4 layer of a published Qwen3.6-35B-A3B quantization (decode, streaming and
            //     prefill widths; the prefill profile's chunk invariance; the invariant profile).
            for (const auto& [format, shared] :
                 {std::pair{QType::U4_G128_ZP_FP16, QType::BF16},
                  std::pair{QType::U4_G32_ZP_FP16, QType::U4_G32_ZP_FP16}}) {
                const Case c = qwen36_a3b_u4(format, shared);
                failures += check_case(c, 91U, {1, 4, 17, 64});
                failures += check_invariance(c, 92U);
                failures += check_invariant_profile(c, 92U);
            }
            for (int layout = 0; layout < 3; ++layout) {
                Case pair{};
                pair.label   = std::string("IQ3 gate pair ") + (layout == 0   ? "XXS"
                                                                : layout == 1 ? "fragment"
                                                                              : "S");
                pair.experts = pair.top_k = pair.config.top_k = 4;
                pair.hidden                                   = layout == 0 ? 1792 : 2048;
                pair.inter                                    = 256;
                pair.gate_up = layout == 2 ? QType::GGML_IQ3_S : QType::GGML_IQ3_XXS;
                pair.down    = QType::GGML_IQ3_S;
                pair.config.activation =
                    layout == 1 ? ops::MoeActivation::GeGluTanh : ops::MoeActivation::SwiGlu;
                pair.config.gate_up_layout = layout == 1 ? ops::MoeGateUpLayout::Interleaved
                                                         : ops::MoeGateUpLayout::Concatenated;
                pair.expert_bias           = layout != 0;
                pair.expert_policy         = ops::LinearPolicy::AllowA8;
                pair.epilogue              = ops::MoeEpilogue::Store;
                const auto seed            = 549U + static_cast<std::uint32_t>(layout);
                failures += check_gate_pair(pair, seed, layout == 1);
            }
            for (const bool bias : {false, true}) {
                Case pair{};
                pair.label   = bias ? "IQ2 gate pair interleaved" : "IQ2 gate pair concatenated";
                pair.experts = pair.top_k = pair.config.top_k = 4;
                pair.hidden                                   = bias ? 2048 : 1792;
                pair.inter                                    = 512;
                pair.gate_up                                  = QType::GGML_IQ2_XXS;
                pair.down                                     = QType::GGML_IQ2_XS;
                pair.config.gate_up_layout =
                    bias ? ops::MoeGateUpLayout::Interleaved : ops::MoeGateUpLayout::Concatenated;
                pair.expert_bias   = bias;
                pair.expert_policy = ops::LinearPolicy::AllowA8;
                pair.epilogue      = ops::MoeEpilogue::Store;
                failures += check_gate_pair(pair, bias ? 637U : 638U, false);
            }
            for (int layout = 0; layout < 3; ++layout) {
                Case pair{};
                pair.label =
                    std::string("IQ2 two-scale gate pair ") + (layout == 0   ? "XS"
                                                               : layout == 1 ? "S"
                                                                             : "S fragment");
                pair.experts = pair.top_k = pair.config.top_k = 4;
                pair.hidden                                   = layout == 0 ? 1792 : 2048;
                pair.inter                                    = 512;
                pair.gate_up               = layout == 0 ? QType::GGML_IQ2_XS : QType::GGML_IQ2_S;
                pair.down                  = QType::GGML_IQ2_XS;
                pair.config.gate_up_layout = layout == 1 ? ops::MoeGateUpLayout::Interleaved
                                                         : ops::MoeGateUpLayout::Concatenated;
                pair.expert_bias           = layout != 0;
                pair.expert_policy         = ops::LinearPolicy::AllowA8;
                pair.epilogue              = ops::MoeEpilogue::Store;
                failures +=
                    check_gate_pair(pair, 673U + static_cast<std::uint32_t>(layout), layout == 2);
                if (layout == 2) {
                    // The single-wave activation stage needs two complete K rounds.
                    // Check both sides of that boundary and the interleaved entry.
                    pair.config.gate_up_layout = ops::MoeGateUpLayout::Interleaved;
                    pair.expert_bias           = false;
                    for (int hidden : {1792, 2048, 2304}) {
                        pair.hidden = hidden;
                        pair.label  = "IQ2 two-scale gate pair fragment K" + std::to_string(hidden);
                        failures += check_gate_pair(pair, 676U + hidden, true);
                    }
                }
            }
            if (!ops::detail::kNativeNvfp4) {
                for (bool split : {false, true}) {
                    Case pair{};
                    pair.label   = split ? "NVFP4 gate pair split" : "NVFP4 gate pair global";
                    pair.experts = pair.top_k = pair.config.top_k = 4;
                    pair.hidden                                   = split ? 2816 : 2048;
                    pair.inter                                    = split ? 704 : 512;
                    pair.gate_up = pair.down   = QType::NVFP4;
                    pair.split_divisors        = split;
                    pair.config.gate_up_layout = split ? ops::MoeGateUpLayout::Concatenated
                                                       : ops::MoeGateUpLayout::Interleaved;
                    pair.expert_bias           = !split;
                    pair.expert_policy         = ops::LinearPolicy::AllowA8;
                    pair.epilogue              = ops::MoeEpilogue::Store;
                    failures += check_gate_pair(pair, split ? 613U : 614U, false);
                }
            }
            // 2c. Experts of an R8 format under an A8 expert policy: the grouped R8 route at decode
            //     and decode widths (every schedule, both stages and each alone; the default
            //     route), in every codebook, K-quant and 32-value ggml format (activations, row
            //     orders, biases, epilogues varied) and in the Qwen3.6-35B-A3B UD-IQ3_XXS mixture
            //     (IQ2_S gate/up, IQ3_XXS down).
            {
                const QType codebooks[] = {
                    QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS, QType::GGML_IQ2_S, QType::GGML_IQ3_XXS,
                    QType::GGML_IQ3_S, QType::GGML_Q3_K, QType::GGML_Q4_K, QType::GGML_Q5_K,
                    QType::GGML_Q6_K, QType::GGML_Q4_0, QType::GGML_Q4_1, QType::GGML_Q5_0,
                    QType::GGML_Q5_1, QType::GGML_IQ4_NL, QType::GGML_IQ4_XS, QType::MXFP4,
                    // The native formats (moe_r8_native.cu, moe_w4a8_native.cu).
                    QType::Q8_G32_FP16, QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::Q6_G64_FP16,
                    QType::U4_G128_ZP_FP16, QType::U4_G32_ZP_FP16, QType::U4_G64_ZP_FP16};
                int index = 0;
                for (const QType q : codebooks) {
                    for (int rep = 0; rep < 2; ++rep, ++index) {
                        Case c;
                        c.experts      = 24;
                        c.top_k        = 4;
                        c.hidden       = 256 * (1 + rep);
                        c.inter        = 256 * (2 - rep);
                        c.shared_inter = 0;
                        c.gate_up = c.down      = q;
                        c.config.top_k          = 4;
                        c.config.activation     = static_cast<ops::MoeActivation>(index % 4);
                        c.config.gate_up_layout = rep ? ops::MoeGateUpLayout::Interleaved
                                                      : ops::MoeGateUpLayout::Concatenated;
                        c.router_bias           = rep == 0;
                        c.selection_bias        = false;
                        c.expert_scale          = rep == 1;
                        c.expert_bias           = rep == 1;
                        c.shared_gate           = false;
                        c.epilogue = rep ? ops::MoeEpilogue::AddResidual : ops::MoeEpilogue::Store;
                        c.label = std::string(qname(q)) + " E24 k4 H" + std::to_string(c.hidden) +
                                  " F" + std::to_string(c.inter) + " act" +
                                  std::to_string(static_cast<int>(c.config.activation)) +
                                  (rep ? " interleaved" : "");
                        failures += check_r8(c, 97U + static_cast<std::uint32_t>(index), {1, 2, 3});
                        failures +=
                            check_invariant_profile(c, 140U + static_cast<std::uint32_t>(index));
                        Case a8          = c;
                        a8.expert_policy = ops::LinearPolicy::AllowA8;
                        a8.label += " A8 policy";
                        failures +=
                            check_case(a8, 99U + static_cast<std::uint32_t>(index), {1, 4, 16, 64});
                    }
                }
                // Stages of different R8 limits from Ada on: IQ3_XXS takes eight tokens, MXFP4
                // four.
                for (const bool fp4_down : {true, false}) {
                    Case m;
                    m.experts = 24; m.top_k = 4; m.hidden = 256; m.inter = 512;
                    m.shared_inter = 0;
                    m.gate_up = fp4_down ? QType::GGML_IQ3_XXS : QType::MXFP4;
                    m.down    = fp4_down ? QType::MXFP4 : QType::GGML_IQ3_XXS;
                    m.config.top_k = 4;
                    m.router_bias = false; m.selection_bias = false; m.expert_scale = false;
                    m.expert_bias = false; m.shared_gate = false;
                    m.epilogue = ops::MoeEpilogue::Store;
                    m.label = std::string(qname(m.gate_up)) + "/" + qname(m.down) + " E24 k4";
                    failures += check_r8(m, 151U + (fp4_down ? 0U : 1U), {1, 3});
                }
                Case c;
                c.label          = "qwen3.6-35b-a3b-like ud-iq3_xxs (iq2s/iq3xxs) E256 k8";
                c.experts        = 256;
                c.top_k          = 8;
                c.hidden         = 2048;
                c.inter          = 512;
                c.shared_inter   = 512;
                c.gate_up        = QType::GGML_IQ2_S;
                c.down           = QType::GGML_IQ3_XXS;
                c.config.top_k   = 8;
                c.router_bias    = false;
                c.selection_bias = false;
                c.expert_scale   = false;
                c.expert_bias    = false;
                c.shared_gate    = true;
                c.epilogue       = ops::MoeEpilogue::AddResidual;
                failures += check_r8(c, 93U, {1, 4});
                failures += check_invariant_profile(c, 93U);
                // gpt-oss-20b-shaped: MXFP4 with H 2880, clamped SwiGLU, interleaved, biases.
                failures += check_r8(oss_like(), 94U, {1, 4});
                // NVFP4 experts (per-tensor divisor 16) take R8 without the native NVFP4 kernels.
                if (!ops::detail::kNativeNvfp4) failures += check_r8(qwen3_like(), 95U, {1, 4});
                failures += check_r8_table();
                failures += check_r8_k_limit(8192, true);
                failures += check_r8_k_limit(12288, false);
                failures += check_r8_wide_jobs();
                failures += check_expert_policy();
                failures += check_prefill_columns();
                failures += check_bank_refusals();
                failures += check_shared_order();
            }
            // IQ2 down. A packed IQ2 gate/up and the streaming register MMA
            // down stage. Full jobs, tail jobs and expert bias.
            for (const auto& [q, width] : {std::pair{QType::GGML_IQ2_XS, 256},
                                           {QType::GGML_IQ2_XS, 512},
                                           {QType::GGML_IQ2_XS, 768},
                                           {QType::GGML_IQ2_S, 256},
                                           {QType::GGML_IQ2_S, 512},
                                           {QType::GGML_IQ2_S, 768}}) {
                Case c{};
                c.label        = std::string("IQ2 down ") + qname(q) + " F" + std::to_string(width);
                c.hidden       = 2048;
                c.inter        = width;
                c.experts      = 16;
                c.top_k        = 8;
                c.config.top_k = 8;
                c.gate_up      = QType::GGML_IQ2_XXS;
                c.down         = q;
                c.expert_policy = ops::LinearPolicy::AllowA8;
                c.expert_bias   = width != 512;
                c.epilogue      = ops::MoeEpilogue::Store;
                failures += check_case(c, 619U, {1, 4, 8, 12, 24});
            }
            // 2d. The grouped W4A8 of a wide prefill call (MoePlan::w4a8), one layer per codec
            // family:
            //     MXFP4 with H 2880 (K of whole 32-value blocks only: the padded tail) and clamped
            //     SwiGLU, the Qwen3.6-35B-A3B GGUF mixtures (Q4_K / Q6_K and IQ2_S / IQ3_XXS),
            //     relu^2 Q5_0 with F 224 (the Up stage and a padded down K), IQ4_NL interleaved
            //     with biases.
            {
                failures += check_w4a8(oss_like(), 111U, {17, 70, 130, 256, 257});
                // Block scales of 2^-2 .. 2^5 (and 2^7; gpt-oss-20b has blocks up to 2^9, 3.7 % of
                // them at 4 or more), where the default draws stay at 2^-9 .. 2^-2: a decode that
                // folds a factor into the f16 group scale (Volta HMMA MXFP4, moe_volta_hmma.cu:
                // dsh) overflows it there, as E8M0 x 2^14 did (an operand of E2M1 x 2^-14). Today's
                // fold (twice the code, half the scale) stays far below f16's range. Most gate/up
                // values clamp (ClampedSwiGlu), which would hide an inf there: the down stage shows
                // it.
                Case big = oss_like();
                big.label += " large E8M0 scales";
                big.mx_shift = 7;
                failures += check_w4a8(big, 114U, {17, 70});
                failures += check_speed_w4a8(big, 115U); // Volta: the HMMA stages themselves
                Case q;
                q.label          = "qwen3.6-35b-a3b-like q4_k/q6_k E256 k8";
                q.experts        = 256;
                q.top_k          = 8;
                q.hidden         = 2048;
                q.inter          = 512;
                q.shared_inter   = 512;
                q.gate_up        = QType::GGML_Q4_K;
                q.down           = QType::GGML_Q6_K;
                q.config.top_k   = 8;
                q.router_bias    = false;
                q.selection_bias = false;
                q.expert_scale   = false;
                q.expert_bias    = false;
                q.shared_gate    = true;
                q.epilogue       = ops::MoeEpilogue::AddResidual;
                failures += check_s8_groups();
                failures += check_w4a8(q, 112U, {17, 40, 96});
                failures += check_speed_w4a8(q, 117U);
                // Q8 experts take the wide tiles from 64 tokens on, two slots each or not.
                Case q8    = q;
                q8.label   = "qwen3.6-35b-a3b-like q8/q8 E256 k8";
                q8.gate_up = q8.down = QType::Q8_G32_FP16;
                failures += check_speed_w4a8(q8, 118U);
                failures += check_relocation(q, 120U, {1, 3, 8, 24, 40});
                // An odd number of full IQ3_S groups. Exercise the
                // original and one-tile jobs, then shuffle the planes.
                Case iq3s         = q;
                iq3s.label        = "IQ3_S down";
                iq3s.gate_up      = QType::GGML_IQ3_XXS;
                iq3s.down         = QType::GGML_IQ3_S;
                iq3s.hidden       = 1024;
                iq3s.inter        = 768;
                iq3s.shared_gate  = false;
                iq3s.shared_inter = 0;
                iq3s.experts      = 64;
                iq3s.top_k = iq3s.config.top_k = 4;
                failures += check_single_subtile_down(iq3s, 463U);
                failures += check_relocation(iq3s, 487U, {1, 5, 17});
                Case iq4xs        = iq3s;
                iq4xs.label       = "IQ4_XS down";
                iq4xs.gate_up     = QType::GGML_IQ3_S;
                iq4xs.down        = QType::GGML_IQ4_XS;
                iq4xs.inter       = 512;
                iq4xs.expert_bias = true;
                failures += check_single_subtile_down(iq4xs, 797U);
                // Exercise direct A8 Down at every admitted job width with and without
                // the four complete K tiles. The A16 and relocated checks run separately.
                failures += check_w4a8(iq4xs, 821U, {17, 40, 65});
                Case six_tiles  = iq4xs;
                six_tiles.label = "IQ4_XS down K=768";
                six_tiles.inter = 768;
                failures += check_w4a8(six_tiles, 823U, {17, 65});
                failures += check_relocation(iq4xs, 809U, {1, 3, 4, 16},
                                             "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16");
                Case iq    = q;
                iq.label   = "qwen3.6-35b-a3b-like iq2_s/iq3_xxs E256 k8";
                iq.gate_up = QType::GGML_IQ2_S;
                iq.down    = QType::GGML_IQ3_XXS;
                failures += check_w4a8(iq, 113U, {17, 96});
                failures += check_relocation(iq, 121U, {1, 4, 17});
                // IQ2_XS short Down keeps the exact K order of the generic
                // two-subtile reference. Also exercise its relocated launch.
                for (int k : {256, 512, 768}) {
                    Case xs         = q;
                    xs.label        = "IQ2_XS short down K=" + std::to_string(k);
                    xs.epilogue     = ops::MoeEpilogue::Store;
                    xs.gate_up      = QType::GGML_IQ2_XXS;
                    xs.up           = QType::GGML_IQ2_XS;
                    xs.down         = QType::GGML_IQ2_XS;
                    xs.hidden       = 1024;
                    xs.inter        = k;
                    xs.experts      = 64;
                    xs.shared_gate  = false;
                    xs.shared_inter = 0;
                    xs.expert_bias  = false;
                    failures += check_iq3_block(xs, 1993U);
                    if (k == 512) {
                        failures += check_relocation(xs, 1997U, {1, 3, 4, 8, 17},
                                                     "rmma.m1.n1.w1x8|rmma.m1.n1.w4x1|a16");
                    }
                }
                // The 1-bit i-quants (UD-IQ1 mixes): 8g +- 1 int8 codes, a scale per 32 values
                // (IQ1_S) or per 16 (IQ1_M).
                Case i1    = q;
                i1.label   = "iq1_s/iq1_m E256 k8";
                i1.gate_up = QType::GGML_IQ1_S;
                i1.down    = QType::GGML_IQ1_M;
                failures += check_w4a8(i1, 119U, {17, 96});
                // A 1280-wide gate has ten 128-value steps for eight K warps.
                // Compare both delta layouts with FP64, then shuffle the planes.
                for (const auto gate : {QType::GGML_IQ1_S, QType::GGML_IQ1_M}) {
                    Case short_gate         = q;
                    short_gate.label        = std::string("IQ1 gate ") + qname(gate);
                    short_gate.gate_up      = gate;
                    short_gate.down         = QType::GGML_IQ2_XXS;
                    short_gate.hidden       = 1280;
                    short_gate.inter        = 256;
                    short_gate.shared_gate  = false;
                    short_gate.shared_inter = 0;
                    short_gate.experts      = 128;
                    short_gate.top_k = short_gate.config.top_k = 4;
                    failures += check_iq1_gate(short_gate, 317U);
                    failures += check_relocation(short_gate, 331U, {1, 5, 17});
                }
                // The low-bit K-quants of the Q2_K mixes: Q2_K (a scale and a min per 16 values)
                // gate/up, Q3_K down.
                Case k2    = q;
                k2.label   = "q2_k/q3_k E256 k8";
                k2.gate_up = QType::GGML_Q2_K;
                k2.down    = QType::GGML_Q3_K;
                failures += check_w4a8(k2, 118U, {17, 96});
                Case n;
                n.label        = "nemotron-like relu2 q5_0 F224";
                n.experts      = 32;
                n.top_k        = 6;
                n.hidden       = 256;
                n.inter        = 224;
                n.shared_inter = 0;
                n.gate_up = n.down    = QType::GGML_Q5_0;
                n.config.top_k        = 6;
                n.config.scoring      = ops::MoeScoring::Sigmoid;
                n.config.routed_scale = 2.5F;
                n.config.activation   = ops::MoeActivation::Relu2;
                n.router_bias         = false;
                n.selection_bias      = true;
                n.expert_scale        = false;
                n.expert_bias         = false;
                n.shared_gate         = false;
                n.epilogue            = ops::MoeEpilogue::Store;
                failures += check_w4a8(n, 114U, {17, 40, 150});
                Case i4;
                i4.label        = "iq4_nl interleaved biased E16 k2";
                i4.experts      = 16;
                i4.top_k        = 2;
                i4.hidden       = 384;
                i4.inter        = 160;
                i4.shared_inter = 0;
                i4.gate_up = i4.down     = QType::GGML_IQ4_NL;
                i4.config.top_k          = 2;
                i4.config.gate_up_layout = ops::MoeGateUpLayout::Interleaved;
                i4.router_bias           = true;
                i4.selection_bias        = false;
                i4.expert_scale          = true;
                i4.expert_bias           = true;
                i4.shared_gate           = false;
                i4.epilogue              = ops::MoeEpilogue::Store;
                failures += check_w4a8(i4, 115U, {17, 90});
                // NVFP4 experts take the grouped W4A8 under AllowA8 on every build (with the
                // native NVFP4 kernels: banks without A4, a W4A16 checkpoint under --activations
                // int8). An AllowA4 expert policy keeps them off it where the build has W4A4
                // kernels: the plan does not pick it and a plan that names it is refused.
                if (ops::detail::generic::w4a8_supports(QType::NVFP4)) {
                    failures += check_w4a8(qwen3_like(), 116U, {17, 96});
                }
                if (!filtering() && ops::detail::generic::w4a4_schedule_count() > 0) {
                    namespace moe   = ops::detail::moe;
                    Case c          = qwen3_like();
                    c.expert_policy = ops::LinearPolicy::AllowA4;
                    const Layer l   = make_layer(c, 117U);
                    auto p          = moe::select_plan(l.weights, c.config, 96, true);
                    if (p.w4a8() || moe::select_plan(l.weights, c.config, 96, false).w4a8()) {
                        std::cerr << c.label << " A4: the grouped W4A8 was picked\n";
                        ++failures;
                    }
                    p.w4a8_gate_up = p.w4a8_down = true;
                    p.volta_hmma   = false;
                    p.job_columns                = moe::kJobColumns;
                    const auto x =
                        random_bf16(static_cast<std::size_t>(96) * c.hidden, 118U, -1.0, 1.0);
                    const auto residual = random_bf16(x.size(), 119U, -2.0, 2.0);
                    bool refused        = false;
                    try {
                        (void)run_op(c, l, x, 0, 96, residual, &p);
                    } catch (const std::invalid_argument&) { refused = true; }
                    if (!refused) {
                        std::cerr << c.label << " A4: a W4A8 plan ran\n";
                        ++failures;
                    }
                    // A pair with one A4 projection is A4 (moe_policy): the A4-recorded bank or
                    // shared projection keeps its A16 route, the other one with it.
                    if (ops::moe_policy(ops::LinearPolicy::AllowA4, ops::LinearPolicy::AllowA8) !=
                            ops::LinearPolicy::AllowA4 ||
                        ops::moe_policy(ops::LinearPolicy::AllowA8, ops::LinearPolicy::AllowA8) !=
                            ops::LinearPolicy::AllowA8 ||
                        ops::moe_policy(ops::LinearPolicy::AllowA4, ops::LinearPolicy::A16Only) !=
                            ops::LinearPolicy::A16Only ||
                        ops::shared_moe_policy(ops::LinearPolicy::AllowA4,
                                               ops::LinearPolicy::AllowA4) !=
                            ops::LinearPolicy::AllowA4) {
                        std::cerr << "moe_policy: wrong pair policy\n";
                        ++failures;
                    }
                    // Under AllowA8 the NVFP4 banks take the grouped W4A8 in a prefill only; a
                    // wide call outside one (a verify) keeps its A16 plan.
                    Case a8          = qwen3_like();
                    a8.expert_policy = ops::LinearPolicy::AllowA8;
                    const Layer l8   = make_layer(a8, 120U);
                    if (!moe::select_plan(l8.weights, a8.config, 96, true).w4a8() ||
                        moe::select_plan(l8.weights, a8.config, 96, false).w4a8()) {
                        std::cerr << a8.label << " A8: grouped W4A8 outside the prefill profile\n";
                        ++failures;
                    }
                    // An NVFP4 shared expert recorded for A4 runs A16 as before (the same bytes as
                    // under A16Only), not W4A4 or W4A8; under AllowA8 it takes the W4A8.
                    Case s          = qwen3_like();
                    s.label         = "qwen3-moe-like nvfp4 shared expert";
                    s.shared_inter  = 128;
                    s.shared_format = QType::NVFP4;
                    s.expert_policy = ops::LinearPolicy::A16Only;
                    Layer ls        = make_layer(s, 121U);
                    const auto sx =
                        random_bf16(static_cast<std::size_t>(40) * s.hidden, 122U, -1.0, 1.0);
                    const auto sres = random_bf16(sx.size(), 123U, -2.0, 2.0);
                    const ops::ScopedPrefillRoutes profile(true);
                    const auto run_shared = [&](ops::LinearPolicy policy) {
                        ls.weights.shared_policy = policy;
                        return run_op(s, ls, sx, 0, 40, sres).out;
                    };
                    const auto a16_out = run_shared(ops::LinearPolicy::A16Only);
                    const auto a4_out  = run_shared(ops::LinearPolicy::AllowA4);
                    const auto a8_out  = run_shared(ops::LinearPolicy::AllowA8);
                    if (a4_out != a16_out || a8_out == a16_out) {
                        std::cerr << s.label << ": A4 shared expert "
                                  << (a4_out != a16_out ? "left the A16 route" : "")
                                  << (a8_out == a16_out ? "; A8 did not take W4A8" : "") << "\n";
                        ++failures;
                    }
                }
            }
            // 3. Route-table plans (routes/<class>.json "moe"): a table that steers both layers to
            //    other schedules, narrower jobs included, must fit moe_workspace_bytes, match the
            //    oracle and keep the prefill profile's chunk invariance.
            failures += check_table_plans();
            failures += check_exact_tiles();
            failures += check_tuner();
            // 4. Refusals.
            if (!filtering()) {
                Case c;
                c.label        = "refusal";
                c.experts      = 8;
                c.top_k        = 2;
                c.hidden       = 64;
                c.inter        = 32;
                c.shared_inter = 0;
                c.gate_up = c.down = QType::BF16;
                c.config.top_k     = 9;
                c.router_bias = c.selection_bias = c.expert_scale = c.expert_bias = c.shared_gate =
                    false;
                c.epilogue    = ops::MoeEpilogue::Store;
                const Layer l = make_layer(c, 5U);
                bool refused  = false;
                try {
                    (void)ops::moe_workspace_bytes(l.weights, c.config, 1, 1);
                } catch (const std::invalid_argument&) { refused = true; }
                if (!refused) {
                    std::cerr << "top_k above E was accepted\n";
                    ++failures;
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "moe test: unexpected exception: " << e.what() << '\n';
        return 1;
    }
    if (!filter_matched(part)) return 1;
    if (failures != 0) {
        std::cerr << "moe: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "moe: all cases passed\n";
    return 0;
}
