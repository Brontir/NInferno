// The Qwen4 hyper-connection Ops (ninferno/ops/qwen4_hc.h) against an FP64 oracle of their stated
// mathematics (llama.cpp qwen4exp.cpp build_hc_mix / build_hc_combine), evaluated
// from the represented inputs and the weights' logical (dequantized) values. Shapes are the model's
// (H 2048, 4 streams, rank 256, 4 inject rows); the formats are those unsloth's quantizations ship.
#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/qwen4_hc.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "ops/qwen4_hc/qwen4_hc_forms.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace qw = ninferno::test::quantized_weight;
using ninferno::ops::Qwen4HcEntry;

namespace {

constexpr int H = 2048, S = 4, K = S * H, Lr = 256;
constexpr float kEps = 1e-6F;

// FP32 outputs of FP32 arithmetic on the same values (the entry update).
PointwiseCriterion fp32_out(double max_ref) { return {2e-6 * max_ref, 2e-6}; }

// The fused form: FP32 throughout, mixed rounded to BF16 once (2^-9 relative at most).
constexpr ReductionCriterion kMixedFused{3e-3, 0.0, 4e-3};
constexpr ReductionCriterion kInjectFused{2e-5, 0.0, 1e-4};
// The int8 form's against the oracle that rounds as it does: a value whose code the FP32 scale tips
// over a half costs a step of its group.
constexpr ReductionCriterion kInjectInt8{2e-4, 0.0, 1e-3};
// The unfused form: xn, the projections' outputs, lo and the gate rounded to BF16 on the way.
constexpr ReductionCriterion kMixedPrefill{1.5e-2, 0.0, 6e-2};
constexpr ReductionCriterion kInjectPrefill{1e-2, 0.0, 4e-2};
// BF16 outputs of FP32 arithmetic (stream mean, group norm).
constexpr ReductionCriterion kBf16Out{3e-3, 0.0, 4e-3};

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

const char* qname(QType q) {
    switch (q) {
    case QType::Q8_G32_FP16:
        return "q8_0";
    case QType::GGML_Q4_K:
        return "q4_k";
    case QType::GGML_Q5_K:
        return "q5_k";
    case QType::GGML_Q6_K:
        return "q6_k";
    case QType::BF16:
        return "bf16";
    default:
        return "?";
    }
}

struct TestWeight {
    DeviceBuffer buffer;
    Weight weight;
    std::vector<double> dense; // [n, k] logical values
    int n = 0, k = 0;
};

TestWeight make_weight(QType q, int n, int k, std::uint32_t seed) {
    TestWeight w;
    w.n = n;
    w.k = k;
    w.dense.resize(std::size_t(n) * k);
    if (q == QType::BF16) {
        const auto host = direct_bf16_weight::make_patterned(n, k, seed);
        w.buffer        = to_device(host.bits);
        w.weight        = host.device_weight(w.buffer.p);
        for (std::size_t i = 0; i < w.dense.size(); ++i) { w.dense[i] = bf16_to_f32(host.bits[i]); }
        return w;
    }
    qw::PatternedWeightOptions options;
    options.row_split_scale = qw::RowSplitScalePattern::Tiny;
    const auto packed       = qw::make_patterned_weight(q, n, k, seed, options);
    w.buffer                = to_device(packed.payload);
    w.weight                = packed.device_weight(w.buffer.p);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) {
            w.dense[std::size_t(r) * k + c] = qw::logical_weight_fp64(packed, r, c);
        }
    }
    return w;
}

double rms(const std::vector<double>& v) {
    long double s = 0;
    for (double x : v) { s += x * x; }
    return std::sqrt(double(s / v.size()));
}

struct Inputs {
    std::vector<float> residual, block, inject, gamma;
};

// Realistic shapes of the values: a residual of unit scale with a few massive channels, block
// outputs below it, injects around zero, and gamma scaled so that the down projection's output is
// of unit scale for this weight (y = gamma-weighted unit vectors dotted with the rows).
Inputs make_inputs(Qwen4HcEntry kind, int tokens, double down_rms, std::uint32_t seed) {
    Inputs in;
    in.residual.resize(std::size_t(K) * tokens);
    fill_uniform(in.residual, seed, -2.0F, 2.0F);
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < S; ++s) {
            in.residual[std::size_t(t) * K + s * H + 7] *= 40.0F;
            in.residual[std::size_t(t) * K + s * H + 1500] *= -25.0F;
        }
    }
    in.block.resize(std::size_t(kind == Qwen4HcEntry::Widen ? K : H) * tokens);
    fill_uniform(in.block, seed + 1, -1.0F, 1.0F);
    round_to_bf16(in.block);
    in.inject.resize(std::size_t(S) * tokens);
    fill_uniform(in.inject, seed + 2, -2.0F, 2.0F);
    in.gamma.resize(K);
    fill_uniform(in.gamma, seed + 3, 0.5F, 1.5F);
    const double g0 = 4.0 / (down_rms * std::sqrt(double(K)));
    for (float& g : in.gamma) { g = float(g * g0); }
    return in;
}

struct Expected {
    std::vector<double> residual, mixed, inject;
};

// The int8 form's rounding: a group of 32 values to codes, `largest` the one of its largest value.
void round_codes(std::vector<double>& v, double largest) {
    for (std::size_t g = 0; g < v.size(); g += 32) {
        double amax = 1e-30;
        for (std::size_t i = g; i < g + 32; ++i) { amax = std::max(amax, std::abs(v[i])); }
        for (std::size_t i = g; i < g + 32; ++i) {
            v[i] = std::nearbyint(v[i] * largest / amax) * amax / largest;
        }
    }
}

double to_bf16(double v) { return bf16_to_f32(f32_to_bf16(static_cast<float>(v))); }

// `apart`: inject rows stored apart from down (FP32 [S, K]), or empty. The rank is up's columns.
// `int8`: the projections' inputs rounded as the int8 form rounds them, down's to an int8, up's to
// two, and either to BF16 against BF16 weights.
Expected oracle(Qwen4HcEntry kind, const Inputs& in, const TestWeight& down, const TestWeight& up,
                const std::vector<float>& apart, int tokens, bool int8 = false) {
    const int rank = up.k;
    Expected e;
    e.residual.resize(std::size_t(K) * tokens);
    e.mixed.resize(std::size_t(H) * tokens);
    e.inject.resize(std::size_t(S) * tokens);
    std::vector<double> xn(K), lo(rank), gate(K);
    for (int t = 0; t < tokens; ++t) {
        double* r = e.residual.data() + std::size_t(t) * K;
        for (int s = 0; s < S; ++s) {
            for (int c = 0; c < H; ++c) {
                const std::size_t k = std::size_t(t) * K + s * H + c;
                const double b      = in.block[std::size_t(t) * H + c];
                switch (kind) {
                case Qwen4HcEntry::Combine:
                    r[s * H + c] = in.residual[k] + 2.0 * sigmoid(in.inject[t * S + s]) * b;
                    break;
                case Qwen4HcEntry::Init:
                    r[s * H + c] = b;
                    break;
                case Qwen4HcEntry::Widen:
                    r[s * H + c] = in.block[k];
                    break;
                case Qwen4HcEntry::Plain:
                    r[s * H + c] = in.residual[k];
                    break;
                }
            }
        }
        double rstd[S];
        for (int s = 0; s < S; ++s) {
            double ss = 0;
            for (int c = 0; c < H; ++c) { ss += r[s * H + c] * r[s * H + c]; }
            rstd[s] = 1.0 / std::sqrt(ss / H + double(kEps));
        }
        for (int k = 0; k < K; ++k) { xn[k] = r[k] * rstd[k / H] * in.gamma[k]; }
        std::vector<double> x = xn;
        if (int8 && down.weight.qtype == QType::BF16) { // rounded before its stream's norm
            for (int k = 0; k < K; ++k) { x[k] = to_bf16(r[k] * in.gamma[k]) * rstd[k / H]; }
        } else if (int8) {
            round_codes(x, 127.0);
        }
        for (int n = 0; n < down.n; ++n) {
            const double* w = down.dense.data() + std::size_t(n) * K;
            double y        = 0;
            for (int k = 0; k < K; ++k) { y += w[k] * x[k]; }
            y /= S;
            if (n < rank) {
                lo[n] = y * sigmoid(y);
            } else {
                e.inject[t * S + (n - rank)] = y;
            }
        }
        for (int r = 0; r < S && !apart.empty(); ++r) {
            double y = 0;
            for (int k = 0; k < K; ++k) { y += double(apart[std::size_t(r) * K + k]) * xn[k]; }
            e.inject[t * S + r] = y / S;
        }
        if (int8 && up.weight.qtype == QType::BF16) {
            for (double& v : lo) { v = to_bf16(v); }
        } else if (int8) {
            round_codes(lo, 127.0 * 256.0 + 127.0);
        }
        for (int k = 0; k < K; ++k) {
            const double* w = up.dense.data() + std::size_t(k) * rank;
            double g        = 0;
            for (int n = 0; n < rank; ++n) { g += w[n] * lo[n]; }
            gate[k] = g;
        }
        for (int c = 0; c < H; ++c) {
            double m = 0;
            for (int s = 0; s < S; ++s) { m += xn[s * H + c] * sigmoid(gate[s * H + c]); }
            e.mixed[std::size_t(t) * H + c] = m / S;
        }
    }
    return e;
}

double max_abs(const std::vector<double>& v) {
    double m = 0;
    for (double x : v) { m = std::max(m, std::abs(x)); }
    return m;
}

const char* entry_name(Qwen4HcEntry k) {
    switch (k) {
    case Qwen4HcEntry::Combine:
        return "combine";
    case Qwen4HcEntry::Init:
        return "init";
    case Qwen4HcEntry::Widen:
        return "widen";
    case Qwen4HcEntry::Plain:
        return "plain";
    }
    return "?";
}

struct Pair {
    TestWeight down, up;
    std::vector<float> apart; // inject rows stored apart from down (FP32 [S, K]), or none
};

// One mix call against the oracle. `ticket_page`: a workspace arena with its own ticket page (the
// program's), else a view over a plain buffer (the op zeroes its tickets in stream order).
// `form`: the Op's own choice for the width (Prompt: under a prompt's routes), or one form forced
// (each runs at every width).
enum class Form { Auto, Prompt, Fused, Unfused };

// Rank-320 weights with separate injection rows. The whole prompt has a three-column
// tail. The halves have the same entry normalization but use one dot per CTA.
// Compare injection bits only: the up and down projections have their own width cuts.
int tiled_inject_case(const Pair& w, std::uint32_t seed) {
    const int sms = device_class().sms, T = 4 * ((sms + 1) / 2) + 3;
    const auto in         = make_inputs(Qwen4HcEntry::Combine, T, rms(w.down.dense), seed);
    DeviceBuffer residual = to_device_f32(in.residual), block = to_device_bf16(in.block);
    DeviceBuffer base = to_device_f32(in.inject), gamma = to_device_f32(in.gamma),
                 apart = to_device_f32(w.apart);
    const ops::Qwen4HcMixWeights weights{Tensor(gamma.p, DType::FP32, {K}), w.down.weight,
                                         w.up.weight, Tensor(apart.p, DType::FP32, {K, S})};
    constexpr auto policy = ops::LinearPolicy::A16Only;
    const auto run        = [&](std::initializer_list<int> calls) {
        DeviceBuffer inject(std::size_t(S) * T * 4);
        int first = 0;
        for (int t : calls) {
            const auto part = [&](const DeviceBuffer& d, DType type, int rows) {
                return Tensor(static_cast<char*>(d.p) + dtype_size(type) * rows * first, type,
                                     {rows, t});
            };
            const ops::Qwen4HcEntryInputs entry{
                Qwen4HcEntry::Combine, part(residual, DType::FP32, K), part(block, DType::BF16, H),
                part(base, DType::FP32, S)};
            DeviceBuffer updated(std::size_t(K) * t * 4), mixed(std::size_t(H) * t * 2);
            ops::Qwen4HcMixOutputs out{Tensor(updated.p, DType::FP32, {K, t}),
                                       Tensor(mixed.p, DType::BF16, {H, t}),
                                       part(inject, DType::FP32, S)};
            DeviceArena arena(ops::qwen4_hc_mix_workspace_bytes(H, weights, policy, t));
            ops::qwen4_hc_mix(entry, weights, kEps, policy, out, arena, nullptr);
            cuda_synchronize();
            first += t;
        }
        return from_device<std::uint32_t>(inject, std::size_t(S) * T);
    };
    if (run({T}) == run({T / 2, T - T / 2})) { return 0; }
    std::cerr << "FAIL: qwen4_hc_mix: splitting the prompt changed separate injection bits\n";
    return 1;
}

int mix_case(const Pair& w, Qwen4HcEntry kind, int tokens, std::uint32_t seed,
             bool ticket_page = true, Form form = Form::Auto) {
    const std::string label =
        std::string("qwen4_hc_mix ") + entry_name(kind) + " down=" + qname(w.down.weight.qtype) +
        " up=" + qname(w.up.weight.qtype) + " rows=" + std::to_string(w.down.n) +
        (w.apart.empty() ? "" : " +4 apart") + " rank=" + std::to_string(w.up.k) +
        " T=" + std::to_string(tokens) + (ticket_page ? "" : " no-page") +
        (form == Form::Fused     ? " fused"
         : form == Form::Unfused ? " unfused"
         : form == Form::Prompt  ? " prompt"
                                 : "");
    const Inputs in   = make_inputs(kind, tokens, rms(w.down.dense), seed);
    const bool inject = w.down.n > w.up.k || !w.apart.empty();

    DeviceBuffer d_res = to_device_f32(in.residual), d_inj = to_device_f32(in.inject);
    DeviceBuffer d_gamma = to_device_f32(in.gamma), d_block = to_device_bf16(in.block);
    DeviceBuffer d_out_res(std::size_t(K) * tokens * 4), d_mixed(std::size_t(H) * tokens * 2);
    DeviceBuffer d_out_inj(std::size_t(S) * tokens * 4);
    ops::Qwen4HcEntryInputs entry;
    entry.kind      = kind;
    entry.residual  = Tensor(d_res.p, DType::FP32, {K, tokens});
    entry.block_out = Tensor(d_block.p, DType::BF16, {kind == Qwen4HcEntry::Widen ? K : H, tokens});
    entry.inject    = Tensor(d_inj.p, DType::FP32, {S, tokens});
    ops::Qwen4HcMixWeights weights{Tensor(d_gamma.p, DType::FP32, {K}), w.down.weight, w.up.weight};
    DeviceBuffer d_apart = w.apart.empty() ? DeviceBuffer(256) : to_device_f32(w.apart);
    if (!w.apart.empty()) { weights.inject = Tensor(d_apart.p, DType::FP32, {K, S}); }
    ops::Qwen4HcMixOutputs out;
    out.residual = kind == Qwen4HcEntry::Plain ? entry.residual
                                               : Tensor(d_out_res.p, DType::FP32, {K, tokens});
    out.mixed    = Tensor(d_mixed.p, DType::BF16, {H, tokens});
    if (inject) { out.inject = Tensor(d_out_inj.p, DType::FP32, {S, tokens}); }
    const ops::ScopedPrefillRoutes routes(form == Form::Prompt);
    using Taken = ops::detail::Qwen4HcForm;
    auto policy = form == Form::Prompt ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
    const auto taken = form == Form::Fused ? Taken::Fused
                       : form == Form::Unfused
                           ? Taken::Unfused
                           : ops::detail::qwen4_hc_form(weights, policy, tokens);
    // linear()'s own tests judge its A8 activations: the chain is held to the oracle over A16.
    if (taken == Taken::Unfused) { policy = ops::LinearPolicy::A16Only; }
    const std::size_t ws =
        ops::detail::qwen4_hc_form_workspace_bytes(taken, H, weights, policy, tokens);
    DeviceArena owning(ticket_page ? ws : 256);
    DeviceBuffer plain(ticket_page ? 256 : ws);
    DeviceArena view(DeviceSpan{plain.p, plain.bytes});
    DeviceArena& arena = ticket_page ? owning : view;
    const Expected ref = oracle(kind, in, w.down, w.up, w.apart, tokens, taken == Taken::Int8);
    // Twice: the second call proves the tickets were left at zero.
    for (int rep = 0; rep < 2; ++rep) {
        if (form == Form::Auto || form == Form::Prompt) {
            ops::qwen4_hc_mix(entry, weights, kEps, policy, out, arena, nullptr);
        } else {
            ops::detail::qwen4_hc_mix_form(taken, entry, weights, kEps, policy, out, arena,
                                           nullptr);
        }
    }
    cuda_synchronize();

    const auto& mixed_within  = taken == Taken::Unfused ? kMixedPrefill : kMixedFused;
    const auto& inject_within = taken == Taken::Fused  ? kInjectFused
                                : taken == Taken::Int8 ? kInjectInt8
                                                       : kInjectPrefill;
    int failures     = 0;
    const auto got_res =
        from_device_f32(kind == Qwen4HcEntry::Plain ? d_res : d_out_res, ref.residual.size());
    failures += verify_pointwise(label + " residual", got_res, ref.residual,
                                 fp32_out(max_abs(ref.residual)));
    failures += verify_reduction(label + " mixed", from_device_bf16(d_mixed, ref.mixed.size()),
                                 ref.mixed, mixed_within);
    if (inject) {
        failures +=
            verify_reduction(label + " inject", from_device_f32(d_out_inj, ref.inject.size()),
                             ref.inject, inject_within);
    }
    return failures;
}

// The values of an FP16 residual (ops::kQwen4HcHalfUnit), exact in FP32.
std::vector<float> half_values(const DeviceBuffer& d, std::size_t n) {
    const auto bits = from_device<std::uint16_t>(d, n);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const int e = (bits[i] >> 10) & 31, m = bits[i] & 1023;
        const double v = e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
        out[i]         = static_cast<float>((bits[i] & 0x8000 ? -v : v) * ops::kQwen4HcHalfUnit);
    }
    return out;
}

// A prompt's calls with the residual in FP16. What a call mixes is what it mixes of the same values
// in FP32, byte for byte; what it writes is the FP32 call's residual, rounded once. First from an
// FP32 residual to an FP16 one, then from that one on, in calls of several widths.
int half_residual_case(const Pair& w, int T, std::uint32_t seed) {
    const std::string label = std::string("qwen4_hc_mix half down=") + qname(w.down.weight.qtype) +
                              " up=" + qname(w.up.weight.qtype) + " T=" + std::to_string(T);
    const Inputs in      = make_inputs(Qwen4HcEntry::Combine, T, rms(w.down.dense), seed);
    const std::size_t n  = std::size_t(K) * T;
    const bool inject    = w.down.n > w.up.k;
    DeviceBuffer d_gamma = to_device_f32(in.gamma), d_block = to_device_bf16(in.block);
    DeviceBuffer d_inj = to_device_f32(in.inject);
    const ops::Qwen4HcMixWeights weights{Tensor(d_gamma.p, DType::FP32, {K}), w.down.weight,
                                         w.up.weight};
    constexpr auto policy = ops::LinearPolicy::AllowA8;
    if (ops::qwen4_hc_half_residual(weights, policy)) {
        std::cerr << "FAIL: " << label << ": a round's call takes FP16\n";
        return 1;
    }
    const ops::ScopedPrefillRoutes routes(true);
    if (!ops::qwen4_hc_half_residual(weights, policy)) { return 0; }
    DeviceArena arena(ops::qwen4_hc_mix_workspace_bytes(H, weights, policy, T));

    struct Got {
        DeviceBuffer residual;
        std::vector<double> mixed, inject;
    };

    const auto run = [&](const DeviceBuffer& from, DType type, DType to,
                         const std::vector<int>& calls) {
        Got got{DeviceBuffer(n * dtype_size(to)), {}, {}};
        DeviceBuffer mixed(std::size_t(H) * T * 2), injects(std::size_t(S) * T * 4);
        const auto part = [](const DeviceBuffer& d, DType t, int rows, int first, int columns) {
            return Tensor(static_cast<char*>(d.p) + dtype_size(t) * rows * first, t,
                          {rows, columns});
        };
        int first = 0;
        for (const int t : calls) {
            const ops::Qwen4HcEntryInputs entry{
                Qwen4HcEntry::Combine, part(from, type, K, first, t),
                part(d_block, DType::BF16, H, first, t), part(d_inj, DType::FP32, S, first, t)};
            ops::Qwen4HcMixOutputs out{part(got.residual, to, K, first, t),
                                       part(mixed, DType::BF16, H, first, t), Tensor{}};
            if (inject) { out.inject = part(injects, DType::FP32, S, first, t); }
            ops::qwen4_hc_mix(entry, weights, kEps, policy, out, arena, nullptr);
            first += t;
        }
        cuda_synchronize();
        got.mixed = from_device_bf16(mixed, std::size_t(H) * T);
        if (inject) { got.inject = from_device_f32(injects, std::size_t(S) * T); }
        return got;
    };
    int failures     = 0;
    const auto check = [&](const Got& half, const Got& full, const char* what) {
        const auto a = half_values(half.residual, n);
        const auto b = from_device_f32(full.residual, n);
        bool rounded = true;
        for (std::size_t i = 0; i < n; ++i) {
            const double least = std::ldexp(ops::kQwen4HcHalfUnit, -25);
            rounded            = rounded &&
                      std::abs(a[i] - b[i]) <= std::max(least, std::ldexp(std::abs(b[i]), -11));
        }
        if (rounded && half.mixed == full.mixed && half.inject == full.inject) { return; }
        std::cerr << "FAIL: " << label << ": " << what << (rounded ? " mixes" : " keeps")
                  << " other values than in FP32\n";
        ++failures;
    };
    const DeviceBuffer start = to_device_f32(in.residual);
    const Got first          = run(start, DType::FP32, DType::FP16, {T});
    check(first, run(start, DType::FP32, DType::FP32, {T}), "the first FP16 residual");
    const DeviceBuffer wide = to_device_f32(half_values(first.residual, n));
    const Got full          = run(wide, DType::FP32, DType::FP32, {T});
    check(run(first.residual, DType::FP16, DType::FP16, {T}), full, "one call");
    if (T > 60) {
        check(run(first.residual, DType::FP16, DType::FP16, {1, 2, 3, 5, 8, 9, 17, T - 45}), full,
              "calls of several widths");
    }
    if (!inject && H == 2048 && T == 513) {
        DeviceBuffer carry(n * 2), mixed(std::size_t(H) * T * 2);
        Tensor dst(carry.p, DType::BF16, {K, T}), out(mixed.p, DType::BF16, {H, T});
        const ops::Qwen4HcEntryInputs entry{
            Qwen4HcEntry::Combine, Tensor(first.residual.p, DType::FP16, {K, T}),
            Tensor(d_block.p, DType::BF16, {H, T}), Tensor(d_inj.p, DType::FP32, {S, T})};
        const auto expected =
            half_values(run(first.residual, DType::FP16, DType::FP16, {T}).residual, n);
        for (int count : {1, 8}) {
            const int columns[] = {0, 7, 48, 57, 79, 148, 340, T - 1};
            const std::span<const int> ending(columns + 8 - count, count);
            ops::qwen4_hc_terminal_mix(entry, weights, kEps, policy, ending, out, dst, arena,
                                       nullptr);
            cuda_synchronize();
            const auto carry_bits = from_device<std::uint16_t>(carry, n);
            const auto live       = from_device_bf16(mixed, std::size_t(H) * T);
            for (std::size_t i = 0; i < n; ++i) {
                if (carry_bits[i] != f32_to_bf16(expected[i])) {
                    std::cerr << "FAIL: " << label << " terminal carry at " << i << '\n';
                    ++failures;
                    break;
                }
            }
            for (int col : ending)
                if (!std::equal(live.begin() + col * H, live.begin() + (col + 1) * H,
                                full.mixed.begin() + col * H)) {
                    std::cerr << "FAIL: " << label << " terminal head at " << col << '\n';
                    ++failures;
                }
        }
    }
    return failures;
}

// A column's bytes are the same in every call that carries it, under the invariant profile and
// under the default one (`fast`), whose rounds take what a prompt's calls do: one call of all the
// columns, a prompt's under `fast`, against calls of each width that has kernels, tiles, passes,
// turns or a cut of its own (a call's rows go in bands where the board has the SMs for them), under
// `fast` a round's and a prompt's. `aliased`: the one call writes mixed over the block output it
// reads. `hidden`: the model's H, or a multiple of it, whose streams have more slices than a CTA of
// the int8 form takes in turn.
int one_arithmetic_case(const Pair& w, bool fast, int T, std::uint32_t seed, int hidden = H) {
    const int wide          = S * hidden;
    const std::string label = std::string("qwen4_hc_mix ") + (fast ? "fast" : "invariant") +
                              " down=" + qname(w.down.weight.qtype) +
                              " up=" + qname(w.up.weight.qtype) + " H=" + std::to_string(hidden) +
                              " T=" + std::to_string(T);
    Inputs in = make_inputs(Qwen4HcEntry::Combine, T * (hidden / H), rms(w.down.dense), seed);
    in.gamma.resize(std::size_t(wide));
    for (int i = K; i < wide; ++i) { in.gamma[i] = in.gamma[i - K]; }
    DeviceBuffer d_res = to_device_f32(in.residual), d_inj = to_device_f32(in.inject);
    DeviceBuffer d_gamma = to_device_f32(in.gamma), d_block = to_device_bf16(in.block);
    const ops::Qwen4HcMixWeights weights{Tensor(d_gamma.p, DType::FP32, {wide}), w.down.weight,
                                         w.up.weight};
    const ops::ScopedInvariantRoutes exact(!fast);
    const auto policy = fast ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
    // Which kinds of call, a round's and a prompt's, have the whole call's form at every width.
    const auto form = [&](bool prompt, int t) {
        const ops::ScopedPrefillRoutes routes(prompt);
        return ops::detail::qwen4_hc_form(weights, policy, t);
    };
    bool one[2] = {};
    for (const bool prompt : {false, true}) {
        one[prompt] = (fast || !prompt) && form(prompt, 1) == form(fast, T) &&
                      form(prompt, T) == form(fast, T);
    }
    if (!one[fast]) {
        std::cout << label << ": not one form on this board, skipped\n";
        return 0;
    }
    DeviceArena arena(ops::qwen4_hc_mix_workspace_bytes(hidden, weights, policy, T));
    const auto run = [&](std::initializer_list<int> calls, bool prompt, bool aliased = false) {
        const ops::ScopedPrefillRoutes routes(prompt);
        DeviceBuffer res(std::size_t(wide) * T * 4), mixed(std::size_t(hidden) * T * 2);
        DeviceBuffer inject(std::size_t(S) * T * 4);
        const DeviceBuffer& out_mixed = aliased ? d_block : mixed;
        const auto part = [](const DeviceBuffer& d, DType type, int rows, int first, int t) {
            return Tensor(static_cast<char*>(d.p) + dtype_size(type) * rows * first, type,
                          {rows, t});
        };
        int first = 0;
        for (const int t : calls) {
            const ops::Qwen4HcEntryInputs entry{Qwen4HcEntry::Combine,
                                                part(d_res, DType::FP32, wide, first, t),
                                                part(d_block, DType::BF16, hidden, first, t),
                                                part(d_inj, DType::FP32, S, first, t)};
            ops::Qwen4HcMixOutputs out{part(res, DType::FP32, wide, first, t),
                                       part(out_mixed, DType::BF16, hidden, first, t),
                                       part(inject, DType::FP32, S, first, t)};
            ops::qwen4_hc_mix(entry, weights, kEps, policy, out, arena, nullptr);
            first += t;
        }
        cuda_synchronize();
        std::vector<std::vector<double>> got{from_device_f32(res, std::size_t(wide) * T),
                                             from_device_bf16(out_mixed, std::size_t(hidden) * T),
                                             from_device_f32(inject, std::size_t(S) * T)};
        return got;
    };
    const auto whole = run({T}, fast);
    bool same        = true;
    for (const bool prompt : {false, true}) {
        if (!one[prompt]) { continue; }
        same = same && run({1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 40, T - 118}, prompt) == whole;
    }
    if (same && run({T}, fast, true) == whole) { return 0; } // the last: it writes over the block
    std::cerr << "FAIL: " << label << ": a column's bytes follow the call that carries it\n";
    return 1;
}

// Two sublayers in a row through ping-pong buffers, decode width, captured once into a CUDA graph
// and replayed: the second mix's entry is the first's residual, its mixed output as the block
// output (a stand-in block) and its inject.
int graph_chain_case(const Pair& a, const Pair& b, int tokens, std::uint32_t seed,
                     ops::LinearPolicy policy = ops::LinearPolicy::A16Only) {
    const bool int8           = policy == ops::LinearPolicy::AllowA8;
    const auto& inject_within = int8 ? kInjectInt8 : kInjectFused;
    const std::string label   = "qwen4_hc_mix graph chain T=" + std::to_string(tokens);
    Inputs in                 = make_inputs(Qwen4HcEntry::Combine, tokens, rms(a.down.dense), seed);
    const Inputs in2     = make_inputs(Qwen4HcEntry::Combine, tokens, rms(b.down.dense), seed + 9);
    const Expected first = oracle(Qwen4HcEntry::Combine, in, a.down, a.up, a.apart, tokens, int8);
    // The second mix sees the first's outputs as the device holds them.
    DeviceBuffer d_res = to_device_f32(in.residual), d_inj = to_device_f32(in.inject);
    DeviceBuffer d_block = to_device_bf16(in.block);
    DeviceBuffer d_g1 = to_device_f32(in.gamma), d_g2 = to_device_f32(in2.gamma);
    DeviceBuffer d_res2(std::size_t(K) * tokens * 4), d_res3(std::size_t(K) * tokens * 4);
    DeviceBuffer d_mix1(std::size_t(H) * tokens * 2), d_mix2(std::size_t(H) * tokens * 2);
    DeviceBuffer d_inj2(std::size_t(S) * tokens * 4), d_inj3(std::size_t(S) * tokens * 4);
    const auto t_res = [&](DeviceBuffer& d) { return Tensor(d.p, DType::FP32, {K, tokens}); };
    const auto t_inj = [&](DeviceBuffer& d) { return Tensor(d.p, DType::FP32, {S, tokens}); };
    const auto t_mix = [&](DeviceBuffer& d) { return Tensor(d.p, DType::BF16, {H, tokens}); };
    ops::Qwen4HcEntryInputs e1{Qwen4HcEntry::Combine, t_res(d_res),
                               Tensor(d_block.p, DType::BF16, {H, tokens}), t_inj(d_inj)};
    ops::Qwen4HcMixOutputs o1{t_res(d_res2), t_mix(d_mix1), t_inj(d_inj2)};
    ops::Qwen4HcEntryInputs e2{Qwen4HcEntry::Combine, t_res(d_res2), t_mix(d_mix1), t_inj(d_inj2)};
    ops::Qwen4HcMixOutputs o2{t_res(d_res3), t_mix(d_mix2), t_inj(d_inj3)};
    ops::Qwen4HcMixWeights w1{Tensor(d_g1.p, DType::FP32, {K}), a.down.weight, a.up.weight};
    ops::Qwen4HcMixWeights w2{Tensor(d_g2.p, DType::FP32, {K}), b.down.weight, b.up.weight};
    const ops::Qwen4HcMixWeights bound{Tensor{}, a.down.weight, a.up.weight};
    DeviceArena arena(ops::qwen4_hc_mix_workspace_bytes(H, bound, policy, tokens));
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    ops::qwen4_hc_mix(e1, w1, kEps, policy, o1, arena, stream);
    ops::qwen4_hc_mix(e2, w2, kEps, policy, o2, arena, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (int rep = 0; rep < 3; ++rep) { cuda_check(cudaGraphLaunch(exec, stream), "launch"); }
    cuda_synchronize(stream);

    int failures = 0;
    failures +=
        verify_pointwise(label + " first residual", from_device_f32(d_res2, first.residual.size()),
                         first.residual, fp32_out(max_abs(first.residual)));
    failures +=
        verify_reduction(label + " first mixed", from_device_bf16(d_mix1, first.mixed.size()),
                         first.mixed, kMixedFused);
    if (int8) {
        failures +=
            verify_reduction(label + " first inject", from_device_f32(d_inj2, first.inject.size()),
                             first.inject, inject_within);
    }
    // The second mix from the first's device outputs (the chain's own rounding is not the Op's).
    Inputs mid;
    mid.residual.resize(std::size_t(K) * tokens);
    {
        const auto r = from_device_f32(d_res2, mid.residual.size());
        for (std::size_t i = 0; i < r.size(); ++i) { mid.residual[i] = float(r[i]); }
        const auto m = from_device_bf16(d_mix1, std::size_t(H) * tokens);
        mid.block.assign(m.begin(), m.end());
        const auto j = from_device_f32(d_inj2, std::size_t(S) * tokens);
        mid.inject.assign(j.begin(), j.end());
        mid.gamma = in2.gamma;
    }
    const Expected second = oracle(Qwen4HcEntry::Combine, mid, b.down, b.up, b.apart, tokens, int8);
    failures += verify_pointwise(label + " second residual",
                                 from_device_f32(d_res3, second.residual.size()), second.residual,
                                 fp32_out(max_abs(second.residual)));
    failures +=
        verify_reduction(label + " second mixed", from_device_bf16(d_mix2, second.mixed.size()),
                         second.mixed, kMixedFused);
    failures +=
        verify_reduction(label + " second inject", from_device_f32(d_inj3, second.inject.size()),
                         second.inject, inject_within);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    return failures;
}

int standalone_cases(int tokens, std::uint32_t seed) {
    int failures       = 0;
    const Inputs in    = make_inputs(Qwen4HcEntry::Combine, tokens, 1.0, seed);
    DeviceBuffer d_res = to_device_f32(in.residual), d_inj = to_device_f32(in.inject);
    DeviceBuffer d_block = to_device_bf16(in.block), d_gamma = to_device_f32(in.gamma);
    const std::string t = " T=" + std::to_string(tokens);

    // combine, in place
    std::vector<double> combined(std::size_t(K) * tokens);
    for (int c = 0; c < tokens; ++c) {
        for (int k = 0; k < K; ++k) {
            const std::size_t i = std::size_t(c) * K + k;
            combined[i]         = in.residual[i] + 2.0 * sigmoid(in.inject[c * S + k / H]) *
                                               in.block[std::size_t(c) * H + k % H];
        }
    }
    Tensor res(d_res.p, DType::FP32, {K, tokens});
    DeviceBuffer carried(std::size_t(K) * tokens * 2);
    Tensor out(carried.p, DType::BF16, {K, tokens});
    ops::qwen4_hc_combine_bf16(res, Tensor(d_block.p, DType::BF16, {H, tokens}),
                               Tensor(d_inj.p, DType::FP32, {S, tokens}), out, nullptr);
    cuda_synchronize();
    failures += verify_reduction("qwen4_hc_combine_bf16" + t,
                                 from_device_bf16(carried, combined.size()), combined, kBf16Out);
    DeviceBuffer separate(combined.size() * sizeof(float));
    Tensor dest(separate.p, DType::FP32, {K, tokens});
    ops::qwen4_hc_combine(res, Tensor(d_block.p, DType::BF16, {H, tokens}),
                          Tensor(d_inj.p, DType::FP32, {S, tokens}), dest, nullptr);
    cuda_synchronize();
    failures += verify_pointwise("qwen4_hc_combine separate" + t,
                                 from_device_f32(separate, combined.size()), combined,
                                 fp32_out(max_abs(combined)));
    ops::qwen4_hc_combine(res, Tensor(d_block.p, DType::BF16, {H, tokens}),
                          Tensor(d_inj.p, DType::FP32, {S, tokens}), res, nullptr);
    cuda_synchronize();
    failures += verify_pointwise("qwen4_hc_combine" + t, from_device_f32(d_res, combined.size()),
                                 combined, fp32_out(max_abs(combined)));

    // grouped norm of the combined residual (as the device holds it)
    const auto r = from_device_f32(d_res, combined.size());
    std::vector<double> normed(std::size_t(K) * tokens);
    for (int c = 0; c < tokens; ++c) {
        for (int s = 0; s < S; ++s) {
            double ss = 0;
            for (int h = 0; h < H; ++h) {
                ss += r[std::size_t(c) * K + s * H + h] * r[std::size_t(c) * K + s * H + h];
            }
            const double inv = 1.0 / std::sqrt(ss / H + double(kEps));
            for (int h = 0; h < H; ++h) {
                const std::size_t i = std::size_t(c) * K + s * H + h;
                normed[i]           = r[i] * inv * in.gamma[s * H + h];
            }
        }
    }
    DeviceBuffer d_norm(std::size_t(K) * tokens * 2);
    Tensor t_norm(d_norm.p, DType::BF16, {K, tokens});
    ops::qwen4_hc_group_rmsnorm(res, Tensor(d_gamma.p, DType::FP32, {K}), kEps, t_norm, nullptr);
    cuda_synchronize();
    failures += verify_reduction("qwen4_hc_group_rmsnorm" + t,
                                 from_device_bf16(d_norm, normed.size()), normed, kBf16Out);
    return failures;
}

int refusal_cases(const Pair& w) {
    int failures = 0;
    DeviceBuffer d_res(std::size_t(K) * 4), d_mixed(std::size_t(H) * 2), d_g(std::size_t(K) * 4);
    DeviceBuffer d_inj(S * 4);
    ops::Qwen4HcEntryInputs entry{Qwen4HcEntry::Combine, Tensor(d_res.p, DType::FP32, {K, 1}),
                                  Tensor(d_mixed.p, DType::BF16, {H, 1}),
                                  Tensor(d_inj.p, DType::FP32, {S, 1})};
    ops::Qwen4HcMixWeights weights{Tensor(d_g.p, DType::FP32, {K}), w.down.weight, w.up.weight};
    // The residual written in place of the one the decode kernels read: refused.
    ops::Qwen4HcMixOutputs out{entry.residual, Tensor(d_mixed.p, DType::BF16, {H, 1}),
                               Tensor(d_inj.p, DType::FP32, {S, 1})};
    DeviceArena arena(1 << 20);
    try {
        ops::qwen4_hc_mix(entry, weights, kEps, ops::LinearPolicy::A16Only, out, arena, nullptr);
        std::cerr << "qwen4_hc_mix: an in-place Combine was accepted\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    // A format the kernels do not read: refused.
    ops::Qwen4HcMixWeights q4 = weights;
    q4.down.qtype             = QType::GGML_IQ3_XXS;
    q4.down.layout            = QuantLayout::GgmlPlanes;
    DeviceBuffer d_res2(std::size_t(K) * 4);
    out.residual = Tensor(d_res2.p, DType::FP32, {K, 1});
    try {
        ops::qwen4_hc_mix(entry, q4, kEps, ops::LinearPolicy::A16Only, out, arena, nullptr);
        std::cerr << "qwen4_hc_mix: an IQ3_XXS down weight was accepted\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    // Inject rows apart, or another rank: the fused kernels refuse them.
    if (!w.apart.empty()) {
        DeviceBuffer d_apart         = to_device_f32(w.apart);
        ops::Qwen4HcMixWeights apart = weights;
        apart.inject                 = Tensor(d_apart.p, DType::FP32, {K, S});
        try {
            ops::detail::qwen4_hc_mix_form(ops::detail::Qwen4HcForm::Fused, entry, apart, kEps,
                                           ops::LinearPolicy::A16Only, out, arena, nullptr);
            std::cerr << "qwen4_hc_mix: the fused form took inject rows apart\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "qwen4_hc: no CUDA device, skipped\n";
        return 0;
    }
    int failures       = 0;
    std::uint32_t seed = 101;
    const auto pair    = [&](QType d, QType u, int rows) {
        Pair p{make_weight(d, rows, K, seed), make_weight(u, K, Lr, seed + 1)};
        seed += 17;
        return p;
    };

    // The trunk's sublayer mix (UD quantizations: Q8_0 down and up) at every width of the fused
    // buckets and two prefill widths.
    {
        const Pair q8 = pair(QType::Q8_G32_FP16, QType::Q8_G32_FP16, Lr + S);
        for (int t : {1, 2, 3, 4, 8, 16, 17, 64}) {
            failures += mix_case(q8, Qwen4HcEntry::Combine, t, 1000 + t);
        }
        failures += mix_case(q8, Qwen4HcEntry::Combine, 4, 77, /*ticket_page*/ false);
        // Both forms at decode widths, whichever the Op takes there.
        for (int t : {1, 4, 8, 16}) {
            failures += mix_case(q8, Qwen4HcEntry::Combine, t, 1100 + t, true, Form::Fused);
            failures += mix_case(q8, Qwen4HcEntry::Combine, t, 1200 + t, true, Form::Unfused);
        }
        for (int t : {1, 8, 17}) { failures += mix_case(q8, Qwen4HcEntry::Init, t, 2000 + t); }
        for (int t : {2, 17}) { failures += mix_case(q8, Qwen4HcEntry::Widen, t, 3000 + t); }
        for (int t : {3, 17}) { failures += mix_case(q8, Qwen4HcEntry::Plain, t, 4000 + t); }
        {
            const ops::ScopedInvariantRoutes exact(true);
            for (int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17}) {
                failures += mix_case(q8, Qwen4HcEntry::Combine, t, 8100 + t);
            }
            failures += mix_case(q8, Qwen4HcEntry::Plain, 13, 8140, false);
        }
        const Pair q8b = pair(QType::Q8_G32_FP16, QType::Q8_G32_FP16, Lr + S);
        failures += graph_chain_case(q8, q8b, 4, 5000);
        const ops::Qwen4HcMixWeights bound{Tensor{}, q8.down.weight, q8.up.weight};
        if (ops::detail::qwen4_hc_takes(ops::detail::Qwen4HcForm::Int8, bound)) {
            // Reuse the same partials workspace on both sides of the short-call boundary.
            for (int t : {3, 4, 8, 12}) {
                failures += graph_chain_case(q8, q8b, t, 5020 + t, ops::LinearPolicy::AllowA8);
            }
        }
        // A prompt's calls: the int8 form's tiles of 8, 16 and 32 columns, and each entry.
        for (int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 36, 70}) {
            failures += mix_case(q8, Qwen4HcEntry::Combine, t, 1300 + t, true, Form::Prompt);
        }
        failures += mix_case(q8, Qwen4HcEntry::Init, 9, 1400, true, Form::Prompt);
        failures += mix_case(q8, Qwen4HcEntry::Widen, 33, 1401, true, Form::Prompt);
        failures += mix_case(q8, Qwen4HcEntry::Plain, 5, 1402, true, Form::Prompt);
        for (int t : {1, 8, 13, 36, 150, 1100}) { failures += half_residual_case(q8, t, 5150 + t); }
        failures += one_arithmetic_case(q8, false, 150, 5100);
        for (int t : {150, 1100}) { failures += one_arithmetic_case(q8, true, t, 5200 + t); }
        for (const QType up : {QType::GGML_Q4_K, QType::GGML_Q5_K, QType::GGML_Q6_K}) {
            const auto profile = pair(QType::Q8_G32_FP16, up, Lr + S);
            failures += mix_case(profile, Qwen4HcEntry::Combine, 13, 5450, true, Form::Prompt);
            failures += mix_case(profile, Qwen4HcEntry::Init, 2, 5460, true, Form::Prompt);
            failures += mix_case(profile, Qwen4HcEntry::Widen, 3, 5461, true, Form::Prompt);
            failures += mix_case(profile, Qwen4HcEntry::Plain, 4, 5462, true, Form::Prompt);
            failures += one_arithmetic_case(profile, true, 150, 5400);
            failures += half_residual_case(profile, 150, 5410);
            if (up == QType::GGML_Q6_K) {
                // A captured Q8_0 Down and Q6_K Up must also consume the preceding
                // mix's outputs at partial widths of the four- and eight-column tiles.
                const ops::ScopedInvariantRoutes exact(true);
                const ops::Qwen4HcMixWeights w{Tensor{}, profile.down.weight, profile.up.weight};
                for (int t : {3, 7}) {
                    if (ops::detail::qwen4_hc_form(w, ops::LinearPolicy::A16Only, t) ==
                        ops::detail::Qwen4HcForm::Fused) {
                        failures += graph_chain_case(profile, profile, t, 5650 + t);
                    }
                }
            }
        }
        const Pair twice{make_weight(QType::Q8_G32_FP16, Lr + S, 2 * K, seed),
                         make_weight(QType::Q8_G32_FP16, 2 * K, Lr, seed + 1)};
        failures += one_arithmetic_case(twice, true, 1100, 5300, 2 * H);
        failures += refusal_cases(q8);
    }

    // Qwen3.8-Flash-Next's mixers: rank 320, a Q8_0 down of the low-rank rows alone and the inject
    // rows FP32 apart (unsloth's hc_*_inject), the unfused form at every width; its head (rank
    // 320, no inject rows).
    {
        constexpr int R = 320;
        Pair flash{make_weight(QType::Q8_G32_FP16, R, K, seed),
                   make_weight(QType::Q8_G32_FP16, K, R, seed + 1),
                   std::vector<float>(std::size_t(S) * K)};
        seed += 17;
        const double down_rms = rms(flash.down.dense);
        fill_uniform(flash.apart, seed, float(-2.0 * down_rms), float(2.0 * down_rms));
        for (int t : {1, 4, 17}) {
            failures += mix_case(flash, Qwen4HcEntry::Combine, t, 9000 + t);
        }
        // The small-grid gate owns one channel instead of a pair.
        const int boundary = std::max(1, device_class().sms * 256 / H);
        for (int n : {boundary, boundary + 1})
            failures += mix_case(flash, Qwen4HcEntry::Combine, n, 9500 + n);
        // Exercise the last rank stripe when a short separate-inject
        // grid grows beyond one wave, with the same low activation on both sides.
        const int inject_limit = std::min(16, device_class().sms / 4);
        for (int t : {std::max(1, inject_limit), inject_limit + 1}) {
            failures += mix_case(flash, Qwen4HcEntry::Combine, t, 20701 + t, true, Form::Unfused);
        }
        failures += tiled_inject_case(flash, 9101);
        failures += mix_case(flash, Qwen4HcEntry::Plain, 3, 9100);
        failures += mix_case(flash, Qwen4HcEntry::Plain, 19, 9102);
        failures += mix_case(flash, Qwen4HcEntry::Init, 2, 9200);
        const Pair head{make_weight(QType::Q8_G32_FP16, R, K, seed + 2),
                        make_weight(QType::Q8_G32_FP16, K, R, seed + 3)};
        for (int t : {1, 17}) { failures += mix_case(head, Qwen4HcEntry::Combine, t, 9300 + t); }
        Pair merged{make_weight(QType::Q8_G32_FP16, R + S, K, seed + 7),
                    make_weight(QType::Q8_G32_FP16, K, R, seed + 8)};
        failures += mix_case(merged, Qwen4HcEntry::Combine, 7, 9450, true, Form::Unfused);
        // A joined rank-320 projection past two blocks an SM. Its inject rows are the projection's,
        // whose kernel changes with the width, so they are held to the reference and not to bits.
        failures += mix_case(merged, Qwen4HcEntry::Combine, 2 * device_class().sms + 3, 9451, true,
                             Form::Unfused);
        Pair q8{make_weight(QType::Q8_G32_FP16, Lr, K, seed + 4),
                make_weight(QType::Q8_G32_FP16, K, Lr, seed + 5), flash.apart};
        failures += refusal_cases(q8);
    }

    // The other formats unsloth ships for hc weights (UD-IQ1_S/IQ2_M up: Q4_K / Q6_K; MTP and
    // block 40: Q4_K / Q5_K / Q6_K; UD-Q8_K_XL up: BF16; the BF16 GGUF).
    const struct {
        QType down, up;
    } formats[] = {{QType::Q8_G32_FP16, QType::GGML_Q4_K}, {QType::Q8_G32_FP16, QType::GGML_Q5_K},
                   {QType::Q8_G32_FP16, QType::GGML_Q6_K}, {QType::Q8_G32_FP16, QType::BF16},
                   {QType::GGML_Q4_K, QType::GGML_Q4_K},   {QType::GGML_Q5_K, QType::GGML_Q5_K},
                   {QType::GGML_Q6_K, QType::GGML_Q6_K},   {QType::BF16, QType::BF16}};

    for (const auto& f : formats) {
        const Pair p = pair(f.down, f.up, Lr + S);
        if (f.down == QType::BF16) {
            for (const auto kind : {Qwen4HcEntry::Combine, Qwen4HcEntry::Init, Qwen4HcEntry::Widen,
                                    Qwen4HcEntry::Plain}) {
                failures += mix_case(p, kind, 13, 6300 + static_cast<int>(kind), true, Form::Fused);
            }
            failures += mix_case(p, Qwen4HcEntry::Combine, 16, 6316, false, Form::Fused);
        }
        for (int t : {1, 8, 17}) { failures += mix_case(p, Qwen4HcEntry::Combine, t, 6000 + t); }
        for (int t : {3, 40}) {
            failures += mix_case(p, Qwen4HcEntry::Combine, t, 6200 + t, true, Form::Prompt);
        }
        failures += one_arithmetic_case(p, false, 150, 6100);
        failures += one_arithmetic_case(p, true, 150, 6300);
        failures += half_residual_case(p, 150, 6400);
    }
    // Boundaries of the grouped normalization register tiles.
    for (int hidden : {512, 1536, 2560, 4096, 4608}) {
        const int n = S * hidden;
        std::vector<float> x(n), g(n);
        fill_uniform(x, 9811, -1.0F, 1.0F);
        fill_uniform(g, 9822, -2.0F, 2.0F);
        std::vector<double> ref(n);
        for (int s = 0; s < S; ++s) {
            double ss = 0;
            for (int i = s * hidden; i < (s + 1) * hidden; ++i) ss += double(x[i]) * x[i];
            for (int i = s * hidden; i < (s + 1) * hidden; ++i)
                ref[i] = double(x[i]) * g[i] / std::sqrt(ss / hidden + kEps);
        }
        auto rx = to_device_f32(x), rg = to_device_f32(g);
        DeviceBuffer y(n * 2);
        Tensor out(y.p, DType::BF16, {n, 1});
        ops::qwen4_hc_group_rmsnorm(Tensor(rx.p, DType::FP32, {n, 1}),
                                    Tensor(rg.p, DType::FP32, {n}), kEps, out, nullptr);
        cuda_synchronize();
        failures += verify_reduction("hc_group_norm H=" + std::to_string(hidden),
                                     from_device_bf16(y, n), ref, kBf16Out);
    }
    // Materialize the PLE residual for short, odd token counts. Exercise
    // both a separate destination and the in-place model call.
    for (int t : {3, 5}) failures += standalone_cases(t, 23091U + t);
    // A wide standalone norm has no inverse-RMS output.
    failures += standalone_cases(33, 7551);
    // A wide MTP batch reaches the packed carry even on a large GPU.
    failures += standalone_cases(48, 9355);
    failures += standalone_cases(113, 9356);
    // The head mixes (no inject rows): the model's (Q8_0) and the MTP head's (Q5_K in UD-IQ3).
    {
        const Pair head = pair(QType::Q8_G32_FP16, QType::Q8_G32_FP16, Lr);
        for (int t : {1, 4, 17}) { failures += mix_case(head, Qwen4HcEntry::Combine, t, 7000 + t); }
        failures += mix_case(head, Qwen4HcEntry::Combine, 20, 7050, true, Form::Prompt);
        failures += half_residual_case(head, 70, 7060);
        failures += half_residual_case(head, 513, 7061);
        const Pair mtp = pair(QType::GGML_Q5_K, QType::GGML_Q5_K, Lr);
        for (int t : {1, 8}) { failures += mix_case(mtp, Qwen4HcEntry::Combine, t, 7100 + t); }
    }
    for (int t : {1, 12, 17, 65}) { failures += standalone_cases(t, 8000 + t); }

    if (failures != 0) {
        std::cerr << "qwen4_hc: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "qwen4_hc: all cases passed\n";
    return 0;
}
