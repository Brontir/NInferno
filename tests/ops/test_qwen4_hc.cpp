// The Qwen4 hyper-connection Ops (ninferno/ops/qwen4_hc.h) against an FP64 oracle of their stated
// mathematics (llama.cpp qwen4exp.cpp build_hc_mix / build_hc_combine / hc_stream_mean), evaluated
// from the represented inputs and the weights' logical (dequantized) values. Shapes are the model's
// (H 2048, 4 streams, rank 256, 4 inject rows); the formats are those unsloth's quantizations ship.
#include "core/arena.h"
#include "core/device.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/qwen4_hc.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "ops/qwen4_hc/qwen4_hc_forms.h"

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
// The prefill form: xn, the projections' outputs, lo and the gate rounded to BF16 on the way.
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
    options.row_split_codes = qw::RowSplitCodePattern::Hashed;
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

// `apart`: inject rows stored apart from down (FP32 [S, K]), or empty. The rank is up's columns.
Expected oracle(Qwen4HcEntry kind, const Inputs& in, const TestWeight& down, const TestWeight& up,
                const std::vector<float>& apart, int tokens) {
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
        for (int n = 0; n < down.n; ++n) {
            const double* w = down.dense.data() + std::size_t(n) * K;
            double y        = 0;
            for (int k = 0; k < K; ++k) { y += w[k] * xn[k]; }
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
// `form`: the Op's own choice for the width, or one form forced (both run at every width).
enum class Form { Auto, Fused, Unfused };

int mix_case(const Pair& w, Qwen4HcEntry kind, int tokens, std::uint32_t seed,
             bool ticket_page = true, Form form = Form::Auto) {
    const std::string label =
        std::string("qwen4_hc_mix ") + entry_name(kind) + " down=" + qname(w.down.weight.qtype) +
        " up=" + qname(w.up.weight.qtype) + " rows=" + std::to_string(w.down.n) +
        (w.apart.empty() ? "" : " +4 apart") + " rank=" + std::to_string(w.up.k) +
        " T=" + std::to_string(tokens) + (ticket_page ? "" : " no-page") +
        (form == Form::Fused     ? " fused"
         : form == Form::Unfused ? " unfused"
                                 : "");
    const Inputs in    = make_inputs(kind, tokens, rms(w.down.dense), seed);
    const Expected ref = oracle(kind, in, w.down, w.up, w.apart, tokens);
    const bool inject  = w.down.n > w.up.k || !w.apart.empty();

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
    const std::size_t ws = ops::qwen4_hc_mix_workspace_bytes(H, w.down.weight, w.up.weight,
                                                             ops::LinearPolicy::A16Only, tokens);
    DeviceArena owning(ticket_page ? ws : 256);
    DeviceBuffer plain(ticket_page ? 256 : ws);
    DeviceArena view(DeviceSpan{plain.p, plain.bytes});
    DeviceArena& arena = ticket_page ? owning : view;
    // The Op's own choice: by width for the fused kernels' weights, else unfused.
    const auto own   = ops::detail::qwen4_hc_fusable(weights) ? ops::detail::qwen4_hc_form(tokens)
                                                              : ops::detail::Qwen4HcForm::Unfused;
    const auto taken = form == Form::Fused     ? ops::detail::Qwen4HcForm::Fused
                       : form == Form::Unfused ? ops::detail::Qwen4HcForm::Unfused
                                               : own;
    // Twice: the second call proves the tickets were left at zero.
    for (int rep = 0; rep < 2; ++rep) {
        if (form == Form::Auto) {
            ops::qwen4_hc_mix(entry, weights, kEps, ops::LinearPolicy::A16Only, out, arena,
                              nullptr);
        } else {
            ops::detail::qwen4_hc_mix_form(taken, entry, weights, kEps, ops::LinearPolicy::A16Only,
                                           out, arena, nullptr);
        }
    }
    cuda_synchronize();

    const bool fused = taken == ops::detail::Qwen4HcForm::Fused;
    int failures     = 0;
    const auto got_res =
        from_device_f32(kind == Qwen4HcEntry::Plain ? d_res : d_out_res, ref.residual.size());
    failures += verify_pointwise(label + " residual", got_res, ref.residual,
                                 fp32_out(max_abs(ref.residual)));
    failures += verify_reduction(label + " mixed", from_device_bf16(d_mixed, ref.mixed.size()),
                                 ref.mixed, fused ? kMixedFused : kMixedPrefill);
    if (inject) {
        failures +=
            verify_reduction(label + " inject", from_device_f32(d_out_inj, ref.inject.size()),
                             ref.inject, fused ? kInjectFused : kInjectPrefill);
    }
    return failures;
}

// Under the invariant route profile a column's bytes are the same in every call that carries it:
// one call of all the columns against calls of each width that has tiles, passes or a cut of its
// own (a wide call's rows go in bands where the board has the SMs for them).
int invariant_case(const Pair& w, std::uint32_t seed) {
    constexpr int T         = 150;
    const std::string label = std::string("qwen4_hc_mix invariant down=") +
                              qname(w.down.weight.qtype) + " up=" + qname(w.up.weight.qtype);
    const Inputs in    = make_inputs(Qwen4HcEntry::Combine, T, rms(w.down.dense), seed);
    DeviceBuffer d_res = to_device_f32(in.residual), d_inj = to_device_f32(in.inject);
    DeviceBuffer d_gamma = to_device_f32(in.gamma), d_block = to_device_bf16(in.block);
    const ops::Qwen4HcMixWeights weights{Tensor(d_gamma.p, DType::FP32, {K}), w.down.weight,
                                         w.up.weight};
    const ops::ScopedInvariantRoutes exact(true);
    DeviceArena arena(ops::qwen4_hc_mix_workspace_bytes(H, w.down.weight, w.up.weight,
                                                        ops::LinearPolicy::A16Only, T));
    const auto run = [&](std::initializer_list<int> calls) {
        DeviceBuffer res(std::size_t(K) * T * 4), mixed(std::size_t(H) * T * 2);
        DeviceBuffer inject(std::size_t(S) * T * 4);
        const auto part = [](const DeviceBuffer& d, DType type, int rows, int first, int t) {
            return Tensor(static_cast<char*>(d.p) + dtype_size(type) * rows * first, type,
                          {rows, t});
        };
        int first = 0;
        for (const int t : calls) {
            const ops::Qwen4HcEntryInputs entry{
                Qwen4HcEntry::Combine, part(d_res, DType::FP32, K, first, t),
                part(d_block, DType::BF16, H, first, t), part(d_inj, DType::FP32, S, first, t)};
            ops::Qwen4HcMixOutputs out{part(res, DType::FP32, K, first, t),
                                       part(mixed, DType::BF16, H, first, t),
                                       part(inject, DType::FP32, S, first, t)};
            ops::qwen4_hc_mix(entry, weights, kEps, ops::LinearPolicy::A16Only, out, arena,
                              nullptr);
            first += t;
        }
        cuda_synchronize();
        std::vector<std::vector<double>> got{from_device_f32(res, std::size_t(K) * T),
                                             from_device_bf16(mixed, std::size_t(H) * T),
                                             from_device_f32(inject, std::size_t(S) * T)};
        return got;
    };
    if (run({T}) == run({1, 6, 16, 17, 40, T - 80})) { return 0; }
    std::cerr << "FAIL: " << label << ": a column's bytes follow the call that carries it\n";
    return 1;
}

// Two sublayers in a row through ping-pong buffers, decode width, captured once into a CUDA graph
// and replayed: the second mix's entry is the first's residual, its mixed output as the block
// output (a stand-in block) and its inject.
int graph_chain_case(const Pair& a, const Pair& b, int tokens, std::uint32_t seed) {
    const std::string label = "qwen4_hc_mix graph chain T=" + std::to_string(tokens);
    Inputs in               = make_inputs(Qwen4HcEntry::Combine, tokens, rms(a.down.dense), seed);
    const Inputs in2     = make_inputs(Qwen4HcEntry::Combine, tokens, rms(b.down.dense), seed + 9);
    const Expected first    = oracle(Qwen4HcEntry::Combine, in, a.down, a.up, a.apart, tokens);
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
    DeviceArena arena(ops::qwen4_hc_mix_workspace_bytes(H, a.down.weight, a.up.weight,
                                                        ops::LinearPolicy::A16Only, tokens));
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    ops::qwen4_hc_mix(e1, w1, kEps, ops::LinearPolicy::A16Only, o1, arena, stream);
    ops::qwen4_hc_mix(e2, w2, kEps, ops::LinearPolicy::A16Only, o2, arena, stream);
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
    const Expected second = oracle(Qwen4HcEntry::Combine, mid, b.down, b.up, b.apart, tokens);
    failures += verify_pointwise(label + " second residual",
                                 from_device_f32(d_res3, second.residual.size()), second.residual,
                                 fp32_out(max_abs(second.residual)));
    failures +=
        verify_reduction(label + " second mixed", from_device_bf16(d_mix2, second.mixed.size()),
                         second.mixed, kMixedFused);
    failures +=
        verify_reduction(label + " second inject", from_device_f32(d_inj3, second.inject.size()),
                         second.inject, kInjectFused);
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
    ops::qwen4_hc_combine(res, Tensor(d_block.p, DType::BF16, {H, tokens}),
                          Tensor(d_inj.p, DType::FP32, {S, tokens}), res, nullptr);
    cuda_synchronize();
    failures += verify_pointwise("qwen4_hc_combine" + t, from_device_f32(d_res, combined.size()),
                                 combined, fp32_out(max_abs(combined)));

    // stream mean and grouped norm of the combined residual (as the device holds it)
    const auto r = from_device_f32(d_res, combined.size());
    std::vector<double> mean(std::size_t(H) * tokens), normed(std::size_t(K) * tokens);
    for (int c = 0; c < tokens; ++c) {
        for (int h = 0; h < H; ++h) {
            double m = 0;
            for (int s = 0; s < S; ++s) { m += r[std::size_t(c) * K + s * H + h]; }
            mean[std::size_t(c) * H + h] = m / S;
        }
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
    DeviceBuffer d_mean(std::size_t(H) * tokens * 2), d_norm(std::size_t(K) * tokens * 2);
    Tensor t_mean(d_mean.p, DType::BF16, {H, tokens}), t_norm(d_norm.p, DType::BF16, {K, tokens});
    ops::qwen4_hc_stream_mean(res, t_mean, nullptr);
    ops::qwen4_hc_group_rmsnorm(res, Tensor(d_gamma.p, DType::FP32, {K}), kEps, t_norm, nullptr);
    cuda_synchronize();
    failures += verify_reduction("qwen4_hc_stream_mean" + t, from_device_bf16(d_mean, mean.size()),
                                 mean, kBf16Out);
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
        const Pair q8b = pair(QType::Q8_G32_FP16, QType::Q8_G32_FP16, Lr + S);
        failures += graph_chain_case(q8, q8b, 4, 5000);
        failures += invariant_case(q8, 5100);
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
        failures += mix_case(flash, Qwen4HcEntry::Plain, 3, 9100);
        failures += mix_case(flash, Qwen4HcEntry::Init, 2, 9200);
        const Pair head{make_weight(QType::Q8_G32_FP16, R, K, seed + 2),
                        make_weight(QType::Q8_G32_FP16, K, R, seed + 3)};
        for (int t : {1, 17}) { failures += mix_case(head, Qwen4HcEntry::Combine, t, 9300 + t); }
        Pair q8{make_weight(QType::Q8_G32_FP16, Lr, K, seed + 4),
                make_weight(QType::Q8_G32_FP16, K, Lr, seed + 5), flash.apart};
        failures += refusal_cases(q8);
    }

    // The other formats unsloth ships for hc weights (UD-IQ1_S/IQ2_M up: Q4_K / Q6_K; MTP and
    // block 40: Q4_K / Q5_K / Q6_K; UD-Q8_K_XL up: BF16; the BF16 GGUF).
    const struct {
        QType down, up;
    } formats[] = {{QType::Q8_G32_FP16, QType::GGML_Q4_K},
                   {QType::Q8_G32_FP16, QType::GGML_Q6_K},
                   {QType::Q8_G32_FP16, QType::BF16},
                   {QType::GGML_Q4_K, QType::GGML_Q4_K},
                   {QType::GGML_Q5_K, QType::GGML_Q5_K},
                   {QType::GGML_Q6_K, QType::GGML_Q6_K},
                   {QType::BF16, QType::BF16}};

    for (const auto& f : formats) {
        const Pair p = pair(f.down, f.up, Lr + S);
        for (int t : {1, 8, 17}) { failures += mix_case(p, Qwen4HcEntry::Combine, t, 6000 + t); }
        failures += invariant_case(p, 6100);
    }
    // The head mixes (no inject rows): the model's (Q8_0) and the MTP head's (Q5_K in UD-IQ3).
    {
        const Pair head = pair(QType::Q8_G32_FP16, QType::Q8_G32_FP16, Lr);
        for (int t : {1, 4, 17}) { failures += mix_case(head, Qwen4HcEntry::Combine, t, 7000 + t); }
        const Pair mtp = pair(QType::GGML_Q5_K, QType::GGML_Q5_K, Lr);
        for (int t : {1, 8}) { failures += mix_case(mtp, Qwen4HcEntry::Combine, t, 7100 + t); }
    }
    for (int t : {1, 17}) { failures += standalone_cases(t, 8000 + t); }

    if (failures != 0) {
        std::cerr << "qwen4_hc: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "qwen4_hc: all cases passed\n";
    return 0;
}
