// The generic MoE Op (ninferno/ops/moe.h) against an FP64 oracle over random geometries: expert
// count, top-k, hidden and expert widths, every expert weight format, both scorings, with and
// without renormalization, scales and biases, all three activations, both gate/up row orders, a
// shared expert with and without its gate, both epilogues, decode, streaming and prefill widths.
// Then the route contract: under the prefill profile a token's bytes do not depend on its call,
// on the default routes and on the plans a route table gives (narrower jobs included).
//
// The oracle evaluates the formula in FP64 from the exact stored-weight decode and rounds where
// the Op's contract rounds (the activation product and each expert's output to BF16; the shared
// expert as the generic projection path stores it). A token whose k-th and (k+1)-th selection
// ranks are closer than a float's resolution is a near-tie the FP32 router may break either way;
// it is counted and not compared.
#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/sha256.h"
#include "core/ggml_frag.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/route_table.h"
#include "ninferno/ops/weight_input.h"
#include "ops/common/native_nvfp4.h"
#include "ops/host_moe/expert_fetch.h"
#include "ops/moe/moe_internal.h"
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
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninferno;
namespace qw = ninferno::test::quantized_weight;

// The Volta down-stage rule from its facts, apart from the production predicate (down_r8_rule):
// a build without tensor mma.sync, and the down bank admitted to R8 at T and at its widest call.
bool expect_down_r8(const ops::MoeWeights& w, std::int32_t t) {
    namespace moe = ops::detail::moe;
    return !build_features().mma_tensor && moe::r8_admits(w, w.down, t) &&
           moe::r8_admits(w, w.down, moe::r8_token_limit(w.down));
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
        options.row_split_codes = qw::RowSplitCodePattern::Hashed;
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
};

struct Layer {
    Matrix router, gate_up, down, shared_gate_up, shared_down, shared_gate;
    Vector router_bias, selection_bias, expert_scale, gate_up_bias, down_bias;
    ops::MoeWeights weights;
    bool has_router_bias = false, has_selection_bias = false, has_expert_scale = false,
         has_expert_bias = false, has_shared = false, has_shared_gate = false;
};

bool relu2(const Case& c) { return c.config.activation == ops::MoeActivation::Relu2; }

Layer make_layer(const Case& c, std::uint32_t seed) {
    Layer l;
    const auto E = c.experts, H = c.hidden, F = c.inter;
    const int sets = relu2(c) ? 1 : 2; // a non-gated expert has up rows only
    l.router  = make_matrix(QType::BF16, E, H, seed + 1, 0.08);
    l.gate_up = make_matrix(c.gate_up, E * sets * F, H + c.input_pad, seed + 2, 0.05, c.mx_shift);
    l.down    = make_matrix(c.down, E * H, F, seed + 3, 0.05, c.mx_shift);
    if (c.split_divisors) {
        split_divisors(l.gate_up, F, seed + 12); // gate and up quantized apart
        split_divisors(l.down, H, seed + 13);
    }
    l.weights.router  = l.router.weight;
    l.weights.gate_up = l.gate_up.weight;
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
        l.shared_gate_up = make_matrix(c.shared_format, sets * c.shared_inter, H, seed + 9);
        l.shared_down    = make_matrix(c.shared_format, H, c.shared_inter, seed + 10);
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

std::vector<double> quantized_a8(const std::vector<double>& v, bool mx = false) {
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
};

// Whether the grouped W4A8 of MXFP4 banks quantizes MXFP8 (the block-scaled MMA): by default on
// sm_120a builds except under --part int8; --part mx8 forces it.
bool g_mx8 = false;

// The stages a plan quantizes: its R8 stages, or both under the grouped W4A8 (MXFP8 where the
// block-scaled MMA takes MXFP4 banks), which the speed profile runs from 64 tokens.
A8Stages a8_stages(const Case& c, const ops::detail::moe::MoePlan& p) {
    if (p.w4a8()) {
        return {p.w4a8_gate_up, p.w4a8_down, g_mx8 && p.w4a8_gate_up && p.w4a8_down &&
                                                 c.gate_up == QType::MXFP4 && c.down == QType::MXFP4};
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
    const std::vector<double> xe = a8.gate_up ? quantized_a8(xw, a8.mx) : xw;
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
    for (int k = 0; k < c.top_k; ++k) {
        const int e = order[k];
        double w    = c.config.renormalize ? score[e] / sum : score[e];
        w *= c.config.routed_scale;
        if (l.has_expert_scale) w *= l.expert_scale.values[e];
        w = static_cast<double>(static_cast<float>(w));
        std::vector<double> mid(F);
        for (int i = 0; i < F; ++i) {
            if (relu2(c)) {
                const int ur = e * F + i;
                const double u = dot(l.gate_up, ur, xe) + (l.has_expert_bias ? l.gate_up_bias.values[ur] : 0.0);
                mid[i] = round_bf16(act(c.config, u, 0.0));
                continue;
            }
            const int gr = e * 2 * F + (interleaved ? 2 * i : i);
            const int ur = e * 2 * F + (interleaved ? 2 * i + 1 : F + i);
            const double g = dot(l.gate_up, gr, xe) + (l.has_expert_bias ? l.gate_up_bias.values[gr] : 0.0);
            const double u = dot(l.gate_up, ur, xe) + (l.has_expert_bias ? l.gate_up_bias.values[ur] : 0.0);
            mid[i] = round_bf16(act(c.config, g, u));
        }
        if (a8.down) mid = quantized_a8(mid, a8.mx);
        for (int h = 0; h < H; ++h) {
            const int row = e * H + h;
            const double y = dot(l.down, row, mid) + (l.has_expert_bias ? l.down_bias.values[row] : 0.0);
            r[h] += w * round_bf16(y);
        }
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
            const double g = dot(l.shared_gate_up, i, x), u = dot(l.shared_gate_up, Fs + i, x);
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

struct Run {
    std::vector<std::uint16_t> out;
    std::size_t peak = 0, capacity = 0;
};

Run run_op(const Case& c, const Layer& l, const std::vector<std::uint16_t>& x, std::int32_t offset,
           std::int32_t t, const std::vector<std::uint16_t>& residual,
           const ops::detail::moe::MoePlan* plan = nullptr) {
    DeviceBuffer dx(static_cast<std::size_t>(t) * c.hidden * 2);
    dx.copy_from_host(x.data() + static_cast<std::size_t>(offset) * c.hidden, dx.bytes);
    DeviceBuffer dout(dx.bytes);
    if (c.epilogue == ops::MoeEpilogue::AddResidual) {
        dout.copy_from_host(residual.data() + static_cast<std::size_t>(offset) * c.hidden, dout.bytes);
    } else {
        check(cudaMemset(dout.p, 0xff, dout.bytes), "poison");
    }
    Run run;
    run.capacity = ops::moe_workspace_bytes(l.weights, c.config, t, t);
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
    std::vector<double> xs(c.hidden), r;
    for (std::int32_t token = 0; token < t; ++token) {
        // Sample: every token of a small call, 12 spread over a large one.
        if (t > 24 && token % (t / 12) != 0) continue;
        const std::size_t base = static_cast<std::size_t>(offset + token) * c.hidden;
        for (int h = 0; h < c.hidden; ++h) xs[h] = from_bf16(x[base + h]);
        if (!reference_token(c, l, xs, r, a8)) {
            ++ties;
            continue;
        }
        ++compared;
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

// Under the prefill profile every call of 17 tokens or more gives a token the same bytes.
int check_invariance(const Case& c, std::uint32_t seed) {
    if (filtered_out(c.label)) return 0;
    const Layer l = make_layer(c, seed);
    const std::int32_t wide = 300;
    const auto x        = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 31, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
    const ops::ScopedPrefillRoutes profile(true);
    const Run reference = run_op(c, l, x, 0, wide, residual);
    int failures = 0;
    const std::pair<std::int32_t, std::int32_t> windows[] = {
        {0, 17}, {0, 64}, {0, 65}, {5, 17}, {100, 200}, {283, 17}, {1, 299}, {17, 130}};
    for (const auto [offset, t] : windows) {
        const Run run = run_op(c, l, x, offset, t, residual);
        if (std::memcmp(run.out.data(), reference.out.data() + static_cast<std::size_t>(offset) * c.hidden,
                        run.out.size() * 2) != 0) {
            std::cerr << c.label << " invariance: window " << offset << "+" << t << " differs\n";
            ++failures;
        }
    }
    if (failures == 0) std::cout << c.label << ": 8 windows byte-identical to the wide call\n";
    return failures;
}

// A call of more than kMoeTileTokens tokens routes once and runs its experts tile by tile
// (run_tiled): under the prefill profile each token gets the bytes a call of its tile alone gives
// it, the output matches the oracle, and the workspace holds one tile's buffers beside the routing.
int check_tiled(const Case& c, std::uint32_t seed) {
    if (filtered_out(c.label + " tiled")) return 0;
    namespace moe           = ops::detail::moe;
    const Layer l           = make_layer(c, seed);
    const std::int32_t tile = moe::moe_tile_tokens();
    const std::int32_t wide = tile + 77;
    const auto x = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 41, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 42, -2.0, 2.0);
    const ops::ScopedPrefillRoutes profile(true);
    const Run tiled   = run_op(c, l, x, 0, wide, residual);
    const A8Stages a8 = a8_stages(c, moe::select_plan(l.weights, c.config, tile, true));
    int failures      = compare_run(c, l, x, residual, 0, wide, tiled, a8,
                                    c.label + " tiled T=" + std::to_string(wide));
    const std::pair<std::int32_t, std::int32_t> windows[] = {{0, tile}, {tile, wide - tile}};
    for (const auto [offset, t] : windows) {
        const Run run = run_op(c, l, x, offset, t, residual);
        if (std::memcmp(run.out.data(),
                        tiled.out.data() + static_cast<std::size_t>(offset) * c.hidden,
                        run.out.size() * 2) != 0) {
            std::cerr << c.label << " tiled: tokens " << offset << "+" << t
                      << " differ from a call of that tile\n";
            ++failures;
        }
    }
    // The bound past a tile grows by the routing only (logits, ids, weights: 4E + 8k bytes a
    // token).
    const std::size_t per_token = 4U * static_cast<std::size_t>(c.experts) + 8U * c.config.top_k;
    const std::size_t at_tile   = ops::moe_workspace_bytes(l.weights, c.config, tile, tile);
    const std::size_t at_wide   = ops::moe_workspace_bytes(l.weights, c.config, wide, wide);
    if (at_wide > at_tile + per_token * static_cast<std::size_t>(wide) + 4096) {
        std::cerr << c.label << " tiled: workspace " << at_wide << " at T=" << wide << " against "
                  << at_tile << " at the tile\n";
        ++failures;
    }
    if (failures == 0) std::cout << c.label << ": tiled call byte-identical to its tiles\n";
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
        const Run reference = run_op(c, l, x, 0, wide, residual);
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

// The grouped R8 route of codebook experts under an A8 expert policy (decode and verify, T up to
// moe::r8_token_limit(bank): 8 on Ada and consumer Blackwell, 4 elsewhere and for FP4 elements or
// some frag banks): every R8 schedule on both stages and on each stage alone against the oracle of
// the quantized activations; a slot's bytes depend on its own activation only, so every call with
// R8 on both stages gives a token the bytes of the widest one whatever its schedule, T or position.
// The default route is the GPU class's A8 route (moe::a8_default_route: R8 on gate/up, an IQ3_XXS
// down of width 512..1023 on the class's down schedule; w4r1 on gate/up for a class without an
// entry); its bytes, too, do not depend on T or position (the heuristic route: a measured table's
// bands may change the down stage between widths). Two exceptions keep A16: a call past the limit
// (prefill: refused for a forced R8 plan), and a bank the kernel quantizes itself (the down stage,
// a padded gate/up) whose K is too wide for a CTA's shared memory (above 10922 at T = 3 or 4, 5461
// at T = 5..8). Any R8 plan under A16Only is refused, and the default route there stays on the
// register MMA.
int check_r8(const Case& base, std::uint32_t seed, const std::vector<std::int32_t>& widths) {
    if (filtered_out(base.label)) return 0;
    namespace moe = ops::detail::moe;
    Case c         = base;
    c.expert_policy = ops::LinearPolicy::AllowA8;
    const Layer l  = make_layer(c, seed);
    // wide: the gate/up bank's limit (the default route's R8 stage); both: R8 on both stages.
    const std::int32_t wide = moe::r8_token_limit(l.weights.gate_up);
    const std::int32_t both = std::min(wide, moe::r8_token_limit(l.weights.down));
    const auto x = random_bf16(static_cast<std::size_t>(moe::kR8Tokens + 1) * c.hidden, seed + 21,
                               -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 22, -2.0, 2.0);
    int failures        = 0;
    // The default plan at T with the given R8 stages.
    const auto forced = [&](std::int32_t t, int gate_up_r8, int down_r8) {
        auto p       = moe::select_plan(l.weights, c.config, t, false);
        p.gate_up_r8 = gate_up_r8;
        p.down_r8    = down_r8;
        p.volta_hmma = false; // the forced stages, not Volta's HMMA plan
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
    for (const std::int32_t t : widths) {
        if (t > both) {
            std::cerr << c.label << ": width " << t << " past the R8 limit " << both << '\n';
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
                if (gu >= 0 && dn >= 0) {
                    same_bytes(run, reference, both, offset, label);
                    if (t != widths.front()) continue; // the oracle once per schedule
                }
                failures += compare_run(c, l, x, residual, offset, t, run, a8_stages(c, p), label);
            }
        }
    }
    // Banks of different limits: each stage alone at its own limit above `both` against the
    // oracle, and one token past it refused.
    for (const bool gate_up_stage : {true, false}) {
        const std::int32_t own =
            moe::r8_token_limit(gate_up_stage ? l.weights.gate_up : l.weights.down);
        if (own <= both) continue;
        const auto at = [&](std::int32_t t) {
            return forced(t, gate_up_stage ? 0 : -1, gate_up_stage ? -1 : 0);
        };
        const auto p           = at(own);
        const Run run          = run_op(c, l, x, 0, own, residual, &p);
        failures += compare_run(c, l, x, residual, 0, own, run, a8_stages(c, p),
                                c.label + " A8 T=" + std::to_string(own) + " (" +
                                    moe::plan_name(p) + ", the stage's own limit)");
        const auto past = at(own + 1);
        bool refused    = false;
        try {
            (void)run_op(c, l, x, 0, own + 1, residual, &past);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) {
            std::cerr << c.label << ": an R8 " << (gate_up_stage ? "gate/up" : "down")
                      << " ran a call of " << own + 1 << " tokens\n";
            ++failures;
        }
    }
    // The shipped default route: the class's A8 route (A16 without one) at every T up to the
    // limit, each token's bytes those of the widest call at any T and position.
    {
        // The heuristic route, not a measured table's plans: the class's shipped table may
        // carry this shape (ad106's does); it comes back afterwards.
        const auto shipped = ops::route_table_status();
        ops::clear_route_table();
        const auto route      = moe::a8_default_route();
        const Run wide_run    = run_op(c, l, x, 0, wide, residual);
        const int down        = route && c.down == QType::GGML_IQ3_XXS && c.inter >= 512 &&
                                 c.inter < 1024
                                     ? route->down
                                     : -1;
        for (std::int32_t t = 1; t <= wide; ++t) {
            const auto p = moe::select_plan(l.weights, c.config, t, false);
            const std::string label = c.label + " A8 default T=" + std::to_string(t) + " (" +
                                      moe::plan_name(p) + ")";
            const int gate_up   = route ? route->gate_up_at(t, l.weights.gate_up) : -1;
            // Without tensor mma.sync the down stage takes the gate/up's R8 schedule too.
            const bool down_r8  = gate_up >= 0 && expect_down_r8(l.weights, t);
            const bool expected = gate_up >= 0 ? p.gate_up_r8 == gate_up &&
                                                     (down_r8 ? p.down_r8 == gate_up
                                                              : p.down_r8 < 0 &&
                                                                    (down < 0 ||
                                                                     p.down_schedule == down))
                                               : p.gate_up_r8 < 0 && p.down_r8 < 0;
            if (!expected) {
                std::cerr << label << ": not the class's A8 route\n";
                ++failures;
            }
            for (std::int32_t offset = 0; offset + t <= wide; offset += std::max(1, wide - t)) {
                const Run run = run_op(c, l, x, offset, t, residual);
                same_bytes(run, wide_run, wide, offset, label + " +" + std::to_string(offset));
                if (t == 1 && offset == 0) {
                    failures +=
                        compare_run(c, l, x, residual, offset, t, run, a8_stages(c, p), label);
                }
            }
        }
        // One token past the limit: A16 by default, a forced R8 stage refused.
        const auto p5 = moe::select_plan(l.weights, c.config, wide + 1, false);
        if (p5.gate_up_r8 >= 0 || p5.down_r8 >= 0) {
            std::cerr << c.label << ": T=" << wide + 1 << " took " << moe::plan_name(p5) << '\n';
            ++failures;
        }
        const auto forced5 = forced(wide + 1, 0, -1);
        bool refused       = false;
        try {
            (void)run_op(c, l, x, 0, wide + 1, residual, &forced5);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) {
            std::cerr << c.label << ": an R8 stage ran a call of " << wide + 1 << " tokens\n";
            ++failures;
        }
        if (shipped.loaded) { (void)ops::load_route_table(shipped.path); }
    }
    // A bank the kernel quantizes itself (here a copy of gate/up: not the layer's own bank) too
    // wide for a CTA's quantized activation keeps A16 at the widths it does not fit (36 bytes per
    // 32 values and slot, 48 KiB; slots: T rounded up to a power of two).
    {
        auto wide_bank = l.weights.gate_up;
        wide_bank.k    = 12288;
        for (std::int32_t t = 1; t <= wide; ++t) {
            const bool fits = t <= 2; // 384 blocks x 36 bytes x 1 or 2 slots; 4 slots 55 KiB
            if (moe::r8_admits(l.weights, wide_bank, t) != fits) {
                std::cerr << c.label << ": K=12288 at T=" << t << " admitted " << !fits << '\n';
                ++failures;
            }
        }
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

// The A8 route under a route table: a band of register-MMA stages keeps its measured schedules
// (the down schedule is not rewritten to the class's) and takes the class's A8 gate/up on top at
// T <= r8_token_limit(), A16 above it; a band marked A16 ("|a16") stays A16 at every T; a band that
// names an R8 stage (the loader keeps those within T = 1..kR8Tokens) runs it to r8_token_limit(),
// and the heuristic streaming register MMA takes the wider calls. Each executed plan matches the
// oracle.
// The grouped W4A8 (MoePlan::w4a8): the prefill plan with both expert stages on the int8 tile,
// against the oracle with both stages' activations quantized per 32 values, and each token's bytes
// those of the widest call at any T and position (no K split; a slot's sums do not depend on its
// job). The widths cross a job (64 slots) and leave partial W4A8 tiles.
int check_w4a8(const Case& base, std::uint32_t seed, const std::vector<std::int32_t>& widths) {
    if (filtered_out(base.label)) return 0;
    namespace moe           = ops::detail::moe;
    Case c                  = base;
    c.expert_policy         = ops::LinearPolicy::AllowA8;
    const Layer l           = make_layer(c, seed);
    const A8Stages a8{true, true, g_mx8 && c.gate_up == QType::MXFP4 && c.down == QType::MXFP4};
    const std::int32_t wide = widths.back();
    const auto x = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 31, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
    // The prefill profile, as the other invariance checks: the shared expert's projections
    // (the generic path) are token-invariant only under it.
    const ops::ScopedPrefillRoutes profile(true);
    int failures      = 0;
    const auto forced = [&](std::int32_t t) {
        auto p = moe::select_plan(l.weights, c.config, t, true);
        p.w4a8_gate_up = p.w4a8_down = true;
        p.volta_hmma   = false; // the forced stages, not Volta's HMMA plan
        return p;
    };
    const auto wide_plan = forced(wide);
    const Run wide_run   = run_op(c, l, x, 0, wide, residual, &wide_plan);
    failures += compare_run(c, l, x, residual, 0, wide, wide_run, a8,
                            c.label + " W4A8 T=" + std::to_string(wide));
    for (const std::int32_t t : widths) {
        if (t == wide) continue;
        const std::int32_t offset = wide - t;
        const auto p              = forced(t);
        const Run run             = run_op(c, l, x, offset, t, residual, &p);
        const std::string label =
            c.label + " W4A8 T=" + std::to_string(t) + "+" + std::to_string(offset);
        failures += compare_run(c, l, x, residual, offset, t, run, a8, label);
        if (std::memcmp(run.out.data(),
                        wide_run.out.data() + static_cast<std::size_t>(offset) * c.hidden,
                        run.out.size() * 2) != 0) {
            std::cerr << label << ": bytes differ from the T=" << wide << " call\n";
            ++failures;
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
            p.volta_hmma   = false;
            const Run run  = run_op(c, l, x, 0, wide, residual, &p);
            failures += compare_run(c, l, x, residual, 0, wide, run, {gate_up, !gate_up},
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

// The speed profile (a Gemma 4 prefill chunk, a verify of many rows) takes the grouped W4A8 from
// kMoeW4a8SpeedMinTokens on, on admitted banks and by default; narrower calls keep the A16 / R8
// plans. The selected wide plan matches the oracle with both stages' activations quantized.
int check_speed_w4a8(const Case& base, std::uint32_t seed) {
    if (filtered_out(base.label)) return 0;
    namespace moe   = ops::detail::moe;
    Case c          = base;
    c.expert_policy = ops::LinearPolicy::AllowA8;
    const Layer l   = make_layer(c, seed);
    const std::int32_t wide   = moe::kMoeW4a8SpeedMinTokens + 32;
    const std::int32_t narrow = moe::kMoeW4a8SpeedMinTokens - 1;
    const auto x = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 31, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 32, -2.0, 2.0);
    const ops::ScopedPrefillRoutes profile(false);
    int failures = 0;
    if (moe::select_plan(l.weights, c.config, narrow, false).w4a8()) {
        std::cerr << c.label << ": the speed profile took W4A8 at T=" << narrow << '\n';
        ++failures;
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

// The default A8 route's gate/up rule on every class: w4r1 (schedule 0) on every bank but a published
// 2-bit codebook one (IQ2_XXS, IQ2_XS, IQ2_S), which takes the class's column; a frag IQ2_S bank
// takes w4r1 too.
// The R8 token limit of a bank on each measured board (host only: synthetic classes with the
// reference table's facts): eight from Ada on, four for the FP4 elements and a frag Q4_0 bank, a
// frag IQ3_XXS / IQ2_S bank at eight below kRmmaLatencySwiGluBytes DRAM bytes per SM cycle (RTX
// 4090, 4060 Ti, 5090) and four at or above it (RTX 5070 Ti) or without a roofline, frag Q4_K at
// eight; Turing four throughout.
int check_r8_bank_limits() {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    struct Board {
        const char* name;
        std::uint32_t pci;
        int major, minor, sms;
        bool roofline;
        int frag_iq; // the limit of a frag IQ3_XXS / IQ2_S bank
        int wide;    // r8_token_limit()
    } boards[] = {{"RTX 4090", 0x2684, 8, 9, 128, true, 8, 8},
                  {"RTX 4060 Ti", 0x2803, 8, 9, 34, true, 8, 8},
                  {"RTX 5090", 0x2B85, 12, 0, 170, true, 8, 8},
                  {"RTX 5070 Ti", 0x2C05, 12, 0, 70, true, 4, 8},
                  {"sm_89 without a roofline", 0, 8, 9, 64, false, 4, 8},
                  {"RTX 2080 Ti", 0x1E07, 7, 5, 68, true, 4, 4}};
    const auto bank = [](QType q, QuantLayout layout) {
        Weight w;
        w.qtype  = q;
        w.layout = layout;
        return w;
    };
    int failures = 0;
    for (const Board& b : boards) {
        DeviceClass d = synthetic_device_class(b.pci, b.major, b.minor, b.sms, 64U << 20,
                                               std::size_t{16} << 30);
        if (b.roofline) {
            d.facts = machine_facts_of(d);
        } else {
            d.facts = MachineFacts{};
        }
        const ScopedDeviceClass scoped(d);
        const struct {
            QType q;
            QuantLayout layout;
            int expected;
        } cases[] = {{QType::GGML_IQ3_XXS, QuantLayout::GgmlFrag, b.frag_iq},
                     {QType::GGML_IQ2_S, QuantLayout::GgmlFrag, b.frag_iq},
                     {QType::GGML_Q4_0, QuantLayout::GgmlFrag, std::min(4, b.wide)},
                     {QType::GGML_Q4_K, QuantLayout::GgmlFrag, b.wide},
                     {QType::GGML_IQ3_XXS, QuantLayout::GgmlBlocks, b.wide},
                     {QType::MXFP4, QuantLayout::GgmlBlocks, std::min(4, b.wide)}};
        for (const auto& c : cases) {
            const int got = moe::r8_token_limit(bank(c.q, c.layout));
            if (got != c.expected) {
                std::cerr << "R8 limit " << b.name << ' ' << qname(c.q)
                          << (c.layout == QuantLayout::GgmlFrag ? " frag" : "") << ": " << got
                          << ", " << c.expected << " expected\n";
                ++failures;
            }
        }
    }
    if (failures == 0) std::cout << "R8 bank limits: the measured boards' rule\n";
    return failures;
}

int check_a8_route_rule() {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    const auto route = moe::a8_default_route();
    if (!route) {
        std::cerr << "A8 route: no default route\n";
        return 1;
    }
    int failures = 0;
    for (std::int32_t t = 1; t <= moe::r8_token_limit(); ++t) {
        for (const QType q : {QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS, QType::GGML_IQ2_S,
                              QType::GGML_IQ3_XXS, QType::GGML_IQ3_S, QType::GGML_Q3_K,
                              QType::GGML_Q4_K, QType::GGML_Q5_K, QType::GGML_Q6_K,
                              QType::GGML_Q4_0}) {
            for (const auto layout : {QuantLayout::GgmlBlocks, QuantLayout::GgmlFrag}) {
                Weight w;
                w.qtype  = q;
                w.layout = layout;
                int row = -1;
                for (std::size_t i = 0; i < moe::A8Route::kRowFormats.size(); ++i) {
                    if (q == moe::A8Route::kRowFormats[i]) row = static_cast<int>(i);
                }
                const int expected = row >= 0 && layout != QuantLayout::GgmlFrag
                                         ? route->gate_up_rows[static_cast<std::size_t>(row)]
                                                              [static_cast<std::size_t>(t - 1)]
                                         : 0;
                if (route->gate_up_at(t, w) != expected) {
                    std::cerr << "A8 route " << qname(q)
                              << (layout == QuantLayout::GgmlFrag ? " frag" : "") << " T=" << t
                              << ": schedule " << route->gate_up_at(t, w) << ", " << expected
                              << " expected\n";
                    ++failures;
                }
            }
        }
    }
    if (failures == 0) {
        std::cout << "A8 route: w4r1 on every gate/up bank but a published 2-bit codebook's\n";
    }
    return failures;
}

int check_r8_table() {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    const auto route = moe::a8_default_route();
    const std::string tuned_down = "rmma.m1.n1.w1x4";
    const std::string tuned      = "rmma.m1.n1.w4x1|" + tuned_down;
    const TempDir scratch("ninferno_test_moe_r8_routes");
    const auto file        = scratch.path() / "routes.json";
    const std::string path = utf8_path(file); // the route-table API takes UTF-8
    // The IQ2_XXS bank's own R8 limit, not the generation's: GA10x's published IQ2_XXS gate/up
    // banks take R8 to eight tokens (ga10x_iq2xxs_r8_wide, #1166).
    Weight iq2_bank;
    iq2_bank.qtype               = QType::GGML_IQ2_XXS;
    iq2_bank.layout              = QuantLayout::GgmlBlocks;
    const std::int32_t iq2_limit = moe::r8_token_limit(iq2_bank);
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
          << entry("iq2xxs", "r8.w4r1|" + tuned_down, iq2_limit) << "]}";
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
        const Layer l = make_layer(c, seed += 2);
        if (q == QType::GGML_IQ2_XXS && moe::r8_token_limit(l.weights.gate_up) != iq2_limit) {
            std::cerr << c.label << ": the layer's IQ2_XXS bank takes R8 to "
                      << moe::r8_token_limit(l.weights.gate_up) << " tokens, the table's band to "
                      << iq2_limit << '\n';
            ++failures;
            continue;
        }
        const auto x = random_bf16(static_cast<std::size_t>(16) * c.hidden, seed + 21, -1.0, 1.0);
        const std::vector<std::uint16_t> residual(x.size(), 0);
        for (std::int32_t t = 1; t <= 16; ++t) {
            const auto p = moe::select_plan(l.weights, c.config, t, false);
            const std::string name = moe::plan_name(p);
            const bool decode = t <= (q == QType::GGML_IQ2_XXS ? iq2_limit : moe::r8_token_limit());
            std::string expected;
            if (q == QType::GGML_IQ3_XXS) {
                // The measured down (1 x 4, which the heuristic route would take to the class's
                // down schedule) under the class's A8 gate/up at decode widths.
                const int s   = route && decode ? route->gate_up_at(t, l.weights.gate_up) : -1;
                const auto r8 = s >= 0 ? moe::r8_schedule_info(s) : moe::R8ScheduleInfo{0, 0};
                expected      = s >= 0 ? "r8.w" + std::to_string(r8.warps) + "r" +
                                        std::to_string(r8.rows) + "|" + tuned_down
                                      : tuned;
            } else if (q == QType::GGML_IQ2_S) {
                expected = tuned + "|a16";
            } else {
                // The named R8 gate/up at decode widths; above the band, the heuristic A16 plan.
                expected = decode ? "r8.w4r1|" + tuned_down
                                  : (p.gate_up_r8 < 0 && p.down_r8 < 0 ? name
                                                                       : "a register-MMA plan");
            }
            if (name != expected) {
                std::cerr << c.label << " T=" << t << ": plan " << name << ", expected " << expected
                          << '\n';
                ++failures;
                continue;
            }
            if (t == 2 || t == 5) {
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

// No K limit on the gate/up whose x the router quantizes: a layer of hidden 12288 (a CTA's
// quantized activation would fit 2 slots, not 4) takes the class's A8 gate/up at every T up to the
// limit; T = 2, 3 and the limit match the oracle, and a token's bytes are the same at T = 1 and at
// the limit.
int check_r8_k_limit() {
    if (filtering()) return 0;
    namespace moe = ops::detail::moe;
    const auto route = moe::a8_default_route();
    Case c;
    c.label = "iq2s/iq3xxs E4 k2 H12288 F256 (A8, router-quantized x)";
    c.experts = 4; c.top_k = 2; c.hidden = 12288; c.inter = 256; c.shared_inter = 0;
    c.gate_up = QType::GGML_IQ2_S;
    c.down    = QType::GGML_IQ3_XXS;
    c.config.top_k = 2;
    c.expert_policy = ops::LinearPolicy::AllowA8;
    c.router_bias = false; c.selection_bias = false; c.expert_scale = false;
    c.expert_bias = false; c.shared_gate = false;
    c.epilogue = ops::MoeEpilogue::Store;
    const Layer l = make_layer(c, 141U);
    const auto x =
        random_bf16(static_cast<std::size_t>(moe::kR8Tokens) * c.hidden, 142U, -1.0, 1.0);
    const std::vector<std::uint16_t> residual(x.size(), 0);
    int failures = 0;
    for (std::int32_t t = 1; t <= moe::r8_token_limit(); ++t) {
        const auto p = moe::select_plan(l.weights, c.config, t, false);
        const bool a8 = route && route->gate_up_at(t, l.weights.gate_up) >= 0;
        const std::string label =
            c.label + " T=" + std::to_string(t) + " (" + moe::plan_name(p) + ")";
        const int down = a8 && expect_down_r8(l.weights, t) ? p.gate_up_r8 : -1;
        if ((p.gate_up_r8 >= 0) != a8 || p.down_r8 != down) {
            std::cerr << label << ": expected " << (a8 ? "A8 gate/up" : "A16") << '\n';
            ++failures;
            continue;
        }
        if (t == 2 || t == 3 || t == moe::r8_token_limit()) {
            const Run run = run_op(c, l, x, 0, t, residual);
            failures += compare_run(c, l, x, residual, 0, t, run, a8_stages(c, p), label);
        }
    }
    {
        const Run one  = run_op(c, l, x, 0, 1, residual);
        const Run wide = run_op(c, l, x, 0, moe::r8_token_limit(), residual);
        if (std::memcmp(one.out.data(), wide.out.data(), one.out.size() * 2) != 0) {
            std::cerr << c.label << ": token 0's bytes differ between T=1 and T="
                      << moe::r8_token_limit() << '\n';
            ++failures;
        }
    }
    if (failures == 0) std::cout << c.label << ": A8 at every width, no K limit on gate/up\n";
    return failures;
}

// The routed experts' activation policy as the loader derives it (ops::prepare_moe_weights from
// the per-expert Uses, the Qwen3.5/3.6 MoE layout): A8 only where every gate, up and down Use
// allows it. A down bank of A16Only Uses keeps the whole layer A16 (no R8 gate/up at any decode
// width); every Use AllowA8 gives AllowA8 and the class's default route. IQ2_S experts, E 4, H 256,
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
    const auto route = moe::a8_default_route();
    int failures     = 0;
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
        for (std::int32_t t = 1; t <= moe::r8_token_limit(); ++t) {
            const auto p = moe::select_plan(w, config, t, false);
            const int expected = a8 && route ? route->gate_up_at(t, w.gate_up) : -1;
            const int down = expected >= 0 && expect_down_r8(w, t) ? expected : -1;
            if (p.gate_up_r8 != expected || p.down_r8 != down) {
                std::cerr << label << " T=" << t << ": " << moe::plan_name(p) << ", gate/up R8 "
                          << expected << " expected\n";
                ++failures;
            }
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
        // Each to its bank's limit (frag Q4_0: four; frag Q4_K: the class's).
        const std::int32_t limit = moe::r8_token_limit(w.gate_up);
        for (std::int32_t t = 1; t <= moe::r8_token_limit(); ++t) {
            const auto p       = moe::select_plan(w, config, t, false);
            const bool admits  = t <= limit;
            const int expected = route && admits ? route->gate_up_at(t, w.gate_up) : -1;
            const int down = expected >= 0 && expect_down_r8(w, t) ? expected : -1;
            if (p.gate_up_r8 != expected || p.down_r8 != down ||
                moe::r8_admits(w, w.gate_up, t) != admits) {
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
        const char* plan;
    } cases[] = {{oss_like(), 83U, 8, "rmma.m1.n1.w4x1|rmma.m1.n1.w4x1"},
                 {oss_like(), 83U, 300, "rmma.m1.n4.w4x1|rmma.m1.n4.w4x1"},
                 {qwen3_like(), 85U, 300, "rmma.m1.n8.w4x1|rmma.m1.n4.w4x1"}};

    for (const auto& k : cases) {
        const Layer l = make_layer(k.c, k.seed);
        const auto plan = ops::detail::moe::plan_name(
            ops::detail::moe::select_plan(l.weights, k.c.config, k.tokens, true));
        if (plan != k.plan) {
            std::cerr << k.c.label << " T=" << k.tokens << ": the table is not steering (" << plan
                      << ")\n";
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

// The fused selection and plan of a decode call (at most 32 assignments: one warp's plan) against
// the separate selection and the CTA plan: the same ids, weights, slots and job list, bit for bit.
// Ties included (logits from a few levels), narrow jobs included (an expert's run cut in several).
int check_warp_plan() {
    if (filtering()) return 0;
    namespace mo = ops::detail::moe;
    int failures = 0;
    std::mt19937 rng(20261001U);
    // Up to 128 assignments: past 32 the fused kernel is select_plan_kernel (one warp a token),
    // within 32 select_plan_warp_kernel.
    constexpr int kMaxA = 128, kMaxT = 16;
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
    for (const int experts : {8, 64, 128, 256, 512}) {
        for (const int top_k : {1, 2, 4, 6, 8}) {
            if (top_k > experts) continue;
            for (int tokens = 1; tokens <= kMaxT && tokens * top_k <= kMaxA; ++tokens) {
                for (const int columns : {mo::kJobColumns, 2, 1}) {
                    for (const int scoring : {0, 1, 2})
                        for (const bool ties : {false, true}) {
                            std::vector<float> host(static_cast<std::size_t>(tokens) * experts);
                            std::uniform_int_distribution<int> level(0, 3);
                            std::normal_distribution<float> normal(0.0F, 2.0F);
                            for (auto& v : host)
                                v = ties ? 0.5F * static_cast<float>(level(rng)) : normal(rng);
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
                            if (out[0] != out[1]) {
                                ++failures;
                                std::cout << "FAIL warp plan E" << experts << " k" << top_k << " T"
                                          << tokens << " columns " << columns << " scoring "
                                          << scoring << (ties ? " ties" : "") << '\n';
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
    std::cout << "warp plan: " << cases << " cases, " << failures << " failures\n";
    return failures;
}

// The routing router (launch_router_simt with select and plan: its last CTA selects on its warps
// and plans) against the router's logits selected and planned by the standalone kernels
// (launch_select, launch_plan), bit for bit: the logits, ids, weights and the whole plan. Every
// expert count up to the routing bound (256), top-k 1..8, one to four tokens, the three scorings,
// with and without an expert scale, and ties: router rows repeated, so whole groups of experts
// share a logit and the lower id must win.
int check_router_route() {
    if (filtering()) return 0;
    namespace mo    = ops::detail::moe;
    int failures    = 0;
    int cases       = 0;
    constexpr int H = 512, kMaxE = 256, kMaxT = mo::kRouterSimtWarps, kMaxA = 32;
    constexpr int kInts = 6 * kMaxA + 1;
    std::mt19937 rng(20261204U);
    std::uint16_t* w = nullptr;
    std::uint16_t* x = nullptr;
    float* logits    = nullptr;
    float* weights   = nullptr;
    float* bias      = nullptr;
    float* scale     = nullptr;
    int* ints        = nullptr;
    int* ticket      = nullptr;
    check(cudaMalloc(&w, sizeof(std::uint16_t) * kMaxE * H), "malloc router");
    check(cudaMalloc(&x, sizeof(std::uint16_t) * kMaxT * H), "malloc x");
    check(cudaMalloc(&logits, sizeof(float) * 2 * kMaxT * kMaxE), "malloc logits");
    check(cudaMalloc(&weights, sizeof(float) * 2 * kMaxA), "malloc weights");
    check(cudaMalloc(&bias, sizeof(float) * kMaxE), "malloc bias");
    check(cudaMalloc(&scale, sizeof(float) * kMaxE), "malloc scale");
    check(cudaMalloc(&ints, sizeof(int) * 2 * kInts), "malloc ints");
    check(cudaMalloc(&ticket, sizeof(int)), "malloc ticket");
    check(cudaMemset(ticket, 0, sizeof(int)), "zero ticket");
    {
        std::normal_distribution<float> normal(0.0F, 0.5F);
        std::uniform_real_distribution<float> uniform(0.5F, 2.0F);
        std::vector<float> b(kMaxE), sc(kMaxE);
        for (auto& v : b) v = normal(rng);
        for (auto& v : sc) v = uniform(rng);
        check(cudaMemcpy(bias, b.data(), sizeof(float) * kMaxE, cudaMemcpyHostToDevice), "bias");
        check(cudaMemcpy(scale, sc.data(), sizeof(float) * kMaxE, cudaMemcpyHostToDevice), "scale");
        std::vector<std::uint16_t> xs(static_cast<std::size_t>(kMaxT) * H);
        for (auto& v : xs) v = to_bf16(normal(rng));
        check(cudaMemcpy(x, xs.data(), sizeof(std::uint16_t) * xs.size(), cudaMemcpyHostToDevice),
              "x");
    }
    for (const int experts : {8, 64, 100, 128, 200, 256}) {
        for (const int ties : {0, 1, 2}) {
            // Ties: 1, 8 distinct rows each repeated over a run of experts (ties within a warp's
            // slice); 2, row e repeats row e % 64 (ties between the warps' 64-expert slices: the
            // merge must break them by the lower id, not by the lane).
            std::normal_distribution<float> normal(0.0F, 0.08F);
            std::vector<std::uint16_t> rows(static_cast<std::size_t>(experts) * H);
            for (int e = 0; e < experts; ++e) {
                const int copy = ties == 1 && e % 8 != 0 ? e - e % 8
                                 : ties == 2 && e >= 64  ? e % 64
                                                         : e;
                for (int i = 0; i < H; ++i) {
                    rows[static_cast<std::size_t>(e) * H + i] =
                        copy != e ? rows[static_cast<std::size_t>(copy) * H + i]
                                  : to_bf16(normal(rng));
                }
            }
            check(cudaMemcpy(w, rows.data(), sizeof(std::uint16_t) * rows.size(),
                             cudaMemcpyHostToDevice),
                  "router");
            for (const int top_k : {1, 2, 4, 6, 8}) {
                if (top_k > experts) continue;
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
                                    mo::launch_router_simt(g, nullptr, &sel, &pl, ticket);
                                }
                                check(cudaDeviceSynchronize(), "route");
                                const int a = tokens * top_k;
                                out[arm].resize(static_cast<std::size_t>(tokens) * experts + kInts +
                                                a);
                                check(cudaMemcpy(out[arm].data(), g.out_f32,
                                                 sizeof(float) * tokens * experts,
                                                 cudaMemcpyDeviceToHost),
                                      "copy logits");
                                check(cudaMemcpy(out[arm].data() + tokens * experts, base,
                                                 sizeof(int) * kInts, cudaMemcpyDeviceToHost),
                                      "copy plan");
                                check(cudaMemcpy(out[arm].data() + tokens * experts + kInts,
                                                 weights + arm * kMaxA, sizeof(float) * a,
                                                 cudaMemcpyDeviceToHost),
                                      "copy weights");
                            }
                            ++cases;
                            if (out[0] != out[1]) {
                                ++failures;
                                std::cout << "FAIL router route E" << experts << " k" << top_k
                                          << " T" << tokens << " scoring " << scoring
                                          << (scaled ? " scaled" : "")
                                          << (ties == 1   ? " ties"
                                              : ties == 2 ? " ties64"
                                                          : "")
                                          << '\n';
                            }
                        }
                    }
                }
            }
        }
    }
    for (void* p :
         {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(logits),
          static_cast<void*>(weights), static_cast<void*>(bias), static_cast<void*>(scale),
          static_cast<void*>(ints), static_cast<void*>(ticket)}) {
        check(cudaFree(p), "free");
    }
    std::cout << "router route: " << cases << " cases, " << failures << " failures\n";
    return failures;
}

// Each bank's refusal per stage (#311), from facts of the format alone: no weights are read, so
// the banks are descriptions at an aligned stand-in address.
// Expert relocation (MoeWeights::gate_up_experts / down_experts: the expert offload's tables).
// Every expert is copied to a shuffled place, odd ones into mapped pinned host memory, and the
// banks are zeroed; the call's bytes equal the banks' at each width, under the plan the op picks
// (R8 at decode widths, the register MMA wider) and, at the widest, the forced grouped W4A8.
int check_relocation(const Case& base, std::uint32_t seed,
                     const std::vector<std::int32_t>& widths) {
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
    for (const Weight* bank : {&l.weights.gate_up, &l.weights.down}) {
        const auto plane            = ops::moe_expert_plane_bytes(*bank, c.experts);
        const std::size_t blob      = align(plane[0]) + align(plane[1]) + plane[2];
        const std::uint8_t* base[3] = {static_cast<const std::uint8_t*>(bank->qdata),
                                       static_cast<const std::uint8_t*>(bank->qhigh),
                                       static_cast<const std::uint8_t*>(bank->scales)};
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
    DeviceBuffer tables(6 * experts * sizeof(void*));
    tables.copy_from_host(table[0].data(), 3 * experts * sizeof(void*));
    check(cudaMemcpy(static_cast<char*>(tables.p) + 3 * experts * sizeof(void*), table[1].data(),
                     3 * experts * sizeof(void*), cudaMemcpyHostToDevice),
          "tables");
    const std::int32_t wide = widths.back();
    const auto x = random_bf16(static_cast<std::size_t>(wide) * c.hidden, seed + 41, -1.0, 1.0);
    const auto residual = random_bf16(x.size(), seed + 42, -2.0, 2.0);

    struct Call {
        std::int32_t t;
        bool w4a8;
    };

    std::vector<Call> calls;
    for (const std::int32_t t : widths) calls.push_back({t, false});
    if (moe::select_plan(l.weights, c.config, wide, true).w4a8() ||
        ops::detail::generic::w4a8_supports(c.gate_up)) {
        calls.push_back({wide, true});
    }
    const auto plan_of = [&](const Call& call) {
        auto p = moe::select_plan(l.weights, c.config, call.t, call.w4a8);
        if (call.w4a8) {
            p.w4a8_gate_up = p.w4a8_down = true;
            p.volta_hmma                 = false;
        }
        return p;
    };
    std::vector<Run> reference;
    for (const Call& call : calls) {
        const ops::ScopedPrefillRoutes profile(call.w4a8);
        const auto p = plan_of(call);
        reference.push_back(run_op(c, l, x, 0, call.t, residual, &p));
    }
    // The banks no longer hold the experts: a stage that reads them shows.
    for (const Weight* bank : {&l.weights.gate_up, &l.weights.down}) {
        const auto plane    = ops::moe_expert_plane_bytes(*bank, c.experts);
        const void* base[3] = {bank->qdata, bank->qhigh, bank->scales};
        for (int q = 0; q < 3; ++q) {
            if (plane[q] != 0) {
                check(cudaMemset(const_cast<void*>(base[q]), 0, plane[q] * experts), "zero plane");
            }
        }
    }
    l.weights.gate_up_experts = static_cast<const std::uint8_t* const*>(tables.p);
    l.weights.down_experts    = reinterpret_cast<const std::uint8_t* const*>(
        static_cast<const char*>(tables.p) + 3 * experts * sizeof(void*));
    int failures = 0;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const ops::ScopedPrefillRoutes profile(calls[i].w4a8);
        const auto p  = plan_of(calls[i]);
        const Run run = run_op(c, l, x, 0, calls[i].t, residual, &p);
        if (std::memcmp(run.out.data(), reference[i].out.data(), run.out.size() * 2) != 0) {
            std::cerr << c.label << " relocated T=" << calls[i].t << (calls[i].w4a8 ? " W4A8" : "")
                      << ": bytes differ from the banks'\n";
            ++failures;
        }
    }
    // The same calls with the misses staged (MoeWeights::staging): the experts in device memory
    // count as held (their gate/up buffer is the "arena"), the host ones are copied first.
    std::size_t slot_bytes =
        ops::moe_expert_slot_bytes(l.weights.gate_up, l.weights.down, c.experts);
    DeviceBuffer staging(64 * slot_bytes);
    DeviceBuffer call_tables(6 * experts * sizeof(void*));
    DeviceBuffer stage_plan(65536);
    l.weights.held_begin    = static_cast<const std::uint8_t*>(device[0].p);
    l.weights.held_end      = static_cast<const std::uint8_t*>(device[0].p) + device[0].bytes;
    l.weights.staging       = static_cast<std::uint8_t*>(staging.p);
    l.weights.staging_bytes = staging.bytes;
    l.weights.call_tables   = static_cast<const std::uint8_t**>(call_tables.p);
    l.weights.stage_plan    = stage_plan.p;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const ops::ScopedPrefillRoutes profile(calls[i].w4a8);
        const auto p  = plan_of(calls[i]);
        const Run run = run_op(c, l, x, 0, calls[i].t, residual, &p);
        if (std::memcmp(run.out.data(), reference[i].out.data(), run.out.size() * 2) != 0) {
            std::cerr << c.label << " staged T=" << calls[i].t << (calls[i].w4a8 ? " W4A8" : "")
                      << ": bytes differ from the banks'\n";
            ++failures;
        }
    }
    // The device-side cache (MoeDeviceCache, CLOCK with fetch admission): banks contiguous in
    // mapped host memory, 12 slots; every call twice, the second finding experts the first
    // admitted. The slots and the tables must agree afterwards.
    {
        const int slots = 12;
        DeviceBuffer arena(static_cast<std::size_t>(slots) * slot_bytes);
        std::vector<int> init_slot(experts, -1), init_expert(slots, -1);
        DeviceBuffer slot_of(experts * sizeof(int)), expert_of(slots * sizeof(int)),
            ref(static_cast<std::size_t>(slots)), hand(sizeof(int)),
            stats(8 * sizeof(unsigned long long)); // admitting calls, then wider ones
        slot_of.copy_from_host(init_slot.data(), slot_of.bytes);
        expert_of.copy_from_host(init_expert.data(), expert_of.bytes);
        check(cudaMemset(ref.p, 0, ref.bytes), "ref");
        check(cudaMemset(hand.p, 0, hand.bytes), "hand");
        check(cudaMemset(stats.p, 0, stats.bytes), "stats");
        ops::MoeDeviceCache dc;
        dc.slot_of    = static_cast<int*>(slot_of.p);
        dc.expert_of  = static_cast<int*>(expert_of.p);
        dc.ref        = static_cast<unsigned char*>(ref.p);
        dc.hand       = static_cast<int*>(hand.p);
        dc.slots      = slots;
        dc.slot_base  = static_cast<std::uint8_t*>(arena.p);
        dc.slot_bytes = slot_bytes;
        std::vector<const std::uint8_t*> contiguous(6 * experts, nullptr);
        int b = 0;
        for (const Weight* bank : {&l.weights.gate_up, &l.weights.down}) {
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
        DeviceBuffer clock_tables(6 * experts * sizeof(void*));
        // Gate/up's three planes then down's: contiguous is [bank][plane][expert] already.
        clock_tables.copy_from_host(contiguous.data(), clock_tables.bytes);
        l.weights.gate_up_experts = static_cast<const std::uint8_t* const*>(clock_tables.p);
        l.weights.down_experts =
            static_cast<const std::uint8_t* const*>(clock_tables.p) + 3 * experts;
        l.weights.held_begin   = static_cast<const std::uint8_t*>(arena.p);
        l.weights.held_end     = static_cast<const std::uint8_t*>(arena.p) + arena.bytes;
        l.weights.device_cache = &dc;
        l.weights.stage_stats  = static_cast<unsigned long long*>(stats.p);
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 0; i < calls.size(); ++i) {
                const ops::ScopedPrefillRoutes profile(calls[i].w4a8);
                const auto p  = plan_of(calls[i]);
                const Run run = run_op(c, l, x, 0, calls[i].t, residual, &p);
                if (std::memcmp(run.out.data(), reference[i].out.data(), run.out.size() * 2) != 0) {
                    std::cerr << c.label << " clock cache pass " << pass << " T=" << calls[i].t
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
            DeviceBuffer maps(experts * sizeof(int)), plan_scratch(std::size_t{65536});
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
            const auto p = plan_of(call);
            (void)run_op(c, l, x, 0, call.t, residual, &p);
            const bool queued = pre.pending == &second.weights;
            const Run run     = run_op(c, second, x, 0, call.t, residual, &p);
            std::size_t want  = 0;
            for (std::size_t i = 0; i < calls.size(); ++i) {
                if (calls[i].t == wide && !calls[i].w4a8) want = i;
            }
            if (!queued || pre.pending != nullptr ||
                std::memcmp(run.out.data(), reference[want].out.data(), run.out.size() * 2) != 0) {
                std::cerr << c.label << " prestaged T=" << wide
                          << (queued ? ": bytes differ from the banks'\n"
                                     : ": the first layer queued no copies\n");
                ++failures;
            }
            l.weights.prestage      = nullptr;
            l.weights.prestage_next = nullptr;
            check(cudaStreamSynchronize(pre.stream), "copy stream");
            (void)cudaEventDestroy(pre.fork);
            (void)cudaEventDestroy(pre.join);
            (void)cudaStreamDestroy(pre.stream);
        }
        // The narrowest call twice more: the second copies nothing (its experts were admitted).
        std::vector<unsigned long long> before(8), after(8);
        {
            const ops::ScopedPrefillRoutes profile(false);
            const Call one{widths.front(), false};
            const auto p = plan_of(one);
            (void)run_op(c, l, x, 0, one.t, residual, &p);
            check(cudaMemcpy(before.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost), "stats");
            (void)run_op(c, l, x, 0, one.t, residual, &p);
            check(cudaMemcpy(after.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost), "stats");
        }
        if (after[2] != before[2] || after[1] == before[1]) {
            std::cerr << c.label << " clock cache: a repeated call copied " << after[2] - before[2]
                      << " experts (want 0 of " << after[1] - before[1] << ")\n";
            ++failures;
        }
        // An admitting call counts in words 0-3, never in a wider call's 4-7.
        if (after[0] != before[0] + 1 || after[4] != before[4] || after[5] != before[5]) {
            std::cerr << c.label << " clock cache: a narrow call counted as "
                      << after[0] - before[0] << " admitting and " << after[4] - before[4]
                      << " wider calls (want 1, 0)\n";
            ++failures;
        }
        std::vector<int> got_slot(experts), got_expert(slots);
        std::vector<unsigned long long> got_stats(8);
        check(cudaMemcpy(got_slot.data(), slot_of.p, slot_of.bytes, cudaMemcpyDeviceToHost),
              "slot_of");
        check(cudaMemcpy(got_expert.data(), expert_of.p, expert_of.bytes, cudaMemcpyDeviceToHost),
              "expert_of");
        check(cudaMemcpy(got_stats.data(), stats.p, stats.bytes, cudaMemcpyDeviceToHost), "stats");
        std::vector<const std::uint8_t*> got_tables(6 * experts);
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
                std::cerr << c.label << " clock cache: slot " << sl << " and expert " << e
                          << " disagree\n";
                ++failures;
            }
        }
        for (std::size_t e = 0; e < experts; ++e) {
            if (got_slot[e] < 0 && got_tables[e] != contiguous[e]) {
                std::cerr << c.label << " clock cache: expert " << e
                          << " is not held but its entry is not the bank's\n";
                ++failures;
            }
        }
        const unsigned long long distinct = got_stats[1], copied = got_stats[2];
        if (held != slots || copied == 0) {
            std::cerr << c.label << " clock cache: " << held << " slots used, " << copied << " of "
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
        std::array<std::size_t, 6> slot_at{};
        (void)ops::moe_expert_slot_bytes(l.weights.gate_up, l.weights.down, c.experts, &slot_at);
        std::array<std::size_t, 6> plane_bytes{};
        std::array<std::vector<std::uint8_t>, 6> host_plane;
        {
            int b = 0;
            for (const Weight* bank : {&l.weights.gate_up, &l.weights.down}) {
                const auto plane = ops::moe_expert_plane_bytes(*bank, c.experts);
                for (int q = 0; q < 3; ++q) {
                    const std::size_t bytes = plane[static_cast<std::size_t>(q)];
                    plane_bytes[static_cast<std::size_t>(3 * b + q)] = bytes;
                    auto& h = host_plane[static_cast<std::size_t>(3 * b + q)];
                    h.resize(bytes * experts);
                    for (std::size_t e = 0; bytes != 0 && e < experts; ++e) {
                        check(cudaMemcpy(h.data() + e * bytes,
                                         table[static_cast<std::size_t>(b)]
                                              [static_cast<std::size_t>(q) * experts + e],
                                         bytes, cudaMemcpyDefault),
                              "host plane");
                    }
                }
                ++b;
            }
        }
        DeviceBuffer arena(static_cast<std::size_t>(slots) * slot_bytes);
        DeviceBuffer all_staging(experts * slot_bytes);
        std::vector<int> init_slot(experts, -1), init_expert(slots, -1);
        DeviceBuffer slot_of(experts * sizeof(int)), expert_of(slots * sizeof(int)),
            ref(static_cast<std::size_t>(slots)), hand(sizeof(int)),
            fetch_state(2 * sizeof(unsigned));
        slot_of.copy_from_host(init_slot.data(), slot_of.bytes);
        expert_of.copy_from_host(init_expert.data(), expert_of.bytes);
        check(cudaMemset(ref.p, 0, ref.bytes), "ref");
        check(cudaMemset(hand.p, 0, hand.bytes), "hand");
        check(cudaMemset(fetch_state.p, 0, fetch_state.bytes), "fetch state");
        ops::MoeDeviceCache dc;
        dc.slot_of    = static_cast<int*>(slot_of.p);
        dc.expert_of  = static_cast<int*>(expert_of.p);
        dc.ref        = static_cast<unsigned char*>(ref.p);
        dc.hand       = static_cast<int*>(hand.p);
        dc.slots      = slots;
        dc.slot_base  = static_cast<std::uint8_t*>(arena.p);
        dc.slot_bytes = slot_bytes;
        for (std::size_t q = 0; q < 6; ++q) dc.plane[q] = plane_bytes[q]; // banks: none
        DeviceBuffer empty_tables(6 * experts * sizeof(void*));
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
                    for (std::size_t q = 0; q < 6; ++q) {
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
        l.weights.gate_up_experts = static_cast<const std::uint8_t* const*>(empty_tables.p);
        l.weights.down_experts =
            static_cast<const std::uint8_t* const*>(empty_tables.p) + 3 * experts;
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
                const ops::ScopedPrefillRoutes profile(calls[i].w4a8);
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

// Two MoE layers in flight on one GPU at once (#882), as two engines run them: each its own stream
// and workspace, E = 128 at T = 1 and E = 256 at T = 4 (router grids of 32 and 64 CTAs). The
// last-block tickets (the SIMT router's route ticket where its last CTA routes, the R8 down stage's
// fused combine) are each call's own, so every call gives the bytes it gives alone. On one device
// counter both grids counted in, a CTA could elect itself last before its own grid had stored and
// route on the logits buffer's previous bytes: every call takes the next of three inputs, so those
// bytes are another input's. Eager calls first, then each stream's calls replayed from its graph
// (the tickets' addresses fixed in the graph, one workspace per stream).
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
        // The default plan with both stages on R8 (as check_r8 forces them), where both banks
        // take R8 at T: the fused combine's run tickets too.
        side.plan = mo::select_plan(side.l.weights, side.c.config, side.t, false);
        if (side.t <= std::min(mo::r8_token_limit(side.l.weights.gate_up),
                               mo::r8_token_limit(side.l.weights.down))) {
            side.plan.gate_up_r8 = 0;
            side.plan.down_r8    = 0;
            side.plan.volta_hmma = false;
        }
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
                          << (simt && side.t <= mo::kRouterSimtWarps && side.t * side.c.top_k <= 32
                                  ? "yes"
                                  : "no")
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
int main(int argc, char** argv) {
    const std::string part = argc == 3 && std::string_view(argv[1]) == "--part" ? argv[2] : "";
    if (argc != 1 && part != "random0" && part != "random1" && part != "random2" &&
        part != "layers" && part != "mx8" && part != "int8" && part != "streams") {
        std::cerr << "usage: ninferno_moe_test "
                     "[--part random0|random1|random2|layers|mx8|int8|streams]\n";
        return 2;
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
            failures += check_w4a8(oss_like(), 111U, {17, 70, 130});
            failures += check_w4a8(oss_like(), 118U, {33, 200, 300});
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
        if (runs("layers")) failures += check_warp_plan();
        if (runs("layers")) failures += check_router_route();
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
            // 2. Shipped-class geometries (oss_like, qwen3_like) on the default routes.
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
                failures += check_tiled(c, 83U);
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
                failures += check_tiled(c, 85U);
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
                        failures += check_r8(c, 97U + static_cast<std::uint32_t>(index), {1, 3});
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
                failures += check_a8_route_rule();
                failures += check_r8_bank_limits();
                failures += check_r8_k_limit();
                failures += check_expert_policy();
                failures += check_bank_refusals();
            }
            // 2d. The grouped W4A8 of a wide prefill call (MoePlan::w4a8), one layer per codec
            // family:
            //     MXFP4 with H 2880 (K of whole 32-value blocks only: the padded tail) and clamped
            //     SwiGLU, the Qwen3.6-35B-A3B GGUF mixtures (Q4_K / Q6_K and IQ2_S / IQ3_XXS),
            //     relu^2 Q5_0 with F 224 (the Up stage and a padded down K), IQ4_NL interleaved
            //     with biases.
            {
                failures += check_w4a8(oss_like(), 111U, {17, 70, 130});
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
                failures += check_w4a8(q, 112U, {17, 40, 96});
                failures += check_speed_w4a8(q, 117U);
                failures += check_relocation(q, 120U, {1, 3, 8, 24, 40});
                Case iq    = q;
                iq.label   = "qwen3.6-35b-a3b-like iq2_s/iq3_xxs E256 k8";
                iq.gate_up = QType::GGML_IQ2_S;
                iq.down    = QType::GGML_IQ3_XXS;
                failures += check_w4a8(iq, 113U, {17, 96});
                failures += check_relocation(iq, 121U, {1, 4, 17});
                // The 1-bit i-quants (UD-IQ1 mixes): 8g +- 1 int8 codes, a scale per 32 values
                // (IQ1_S) or per 16 (IQ1_M).
                Case i1    = q;
                i1.label   = "iq1_s/iq1_m E256 k8";
                i1.gate_up = QType::GGML_IQ1_S;
                i1.down    = QType::GGML_IQ1_M;
                failures += check_w4a8(i1, 119U, {17, 96});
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
