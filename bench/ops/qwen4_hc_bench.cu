// Qwen4 hyper-connection mix (ninferno/ops/qwen4_hc.h) at decode and verify widths: a chain of
// `--mixes` sublayer mixes (each its own weights, so the chain streams them from DRAM as a decode
// step does; 83 by default, Qwen4-35B-A3B's 82 sublayers and the head), captured in one CUDA graph
// and replayed. Prints the chain's time a replay, its time a mix, and the DRAM bound of the weight
// bytes at the probe's read rate; `--linear` also times the two projections through linear() (the
// unfused form's GEMMs) on the same chain; `--exact` captures in the invariant profile with BF16
// activations (--activations exact); `--prefill` takes the routes of a prompt's calls, and `--half`
// with it keeps the residual in FP16.
#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/qwen4_hc.h"
#include "ninferno_bench_common.h"
#include "ops/generic/random_weight.h"
#include "ops/qwen4_hc/qwen4_hc_forms.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninferno;

namespace {

constexpr int H = 2048, S = 4, K = S * H, Lr = 256;

QType parse_format(std::string_view v) {
    if (v == "q8") return QType::Q8_G32_FP16;
    if (v == "q4k") return QType::GGML_Q4_K;
    if (v == "q5k") return QType::GGML_Q5_K;
    if (v == "q6k") return QType::GGML_Q6_K;
    if (v == "bf16") return QType::BF16;
    throw std::invalid_argument("format: q8, q4k, q5k, q6k or bf16");
}

std::vector<int> parse_list(const std::string& v) {
    std::vector<int> out;
    std::size_t b = 0;
    while (b < v.size()) {
        std::size_t e = v.find(',', b);
        if (e == std::string::npos) e = v.size();
        out.push_back(std::stoi(v.substr(b, e - b)));
        b = e + 1;
    }
    return out;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

double weight_bytes(const Weight& w) {
    return static_cast<double>(w.priced_bytes != 0 ? w.priced_bytes : w.payload_bytes);
}

// The median of `samples` replays of `exec`, ms.
double time_graph(cudaGraphExec_t exec, cudaStream_t stream, int samples) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");
    for (int i = 0; i < 3; ++i) check(cudaGraphLaunch(exec, stream), "warm-up");
    std::vector<float> ms(samples);
    for (int i = 0; i < samples; ++i) {
        check(cudaEventRecord(a, stream), "record");
        check(cudaGraphLaunch(exec, stream), "launch");
        check(cudaEventRecord(b, stream), "record");
        check(cudaEventSynchronize(b), "sync");
        check(cudaEventElapsedTime(&ms[i], a, b), "elapsed");
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(ms.begin(), ms.end());
    return ms[samples / 2];
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> tokens{1, 2, 4, 8};
    int mixes = 83, samples = 31;
    QType down_q = QType::Q8_G32_FP16, up_q = QType::Q8_G32_FP16;
    bool with_linear = false;
    bool exact       = false;
    bool prefill     = false;
    bool half        = false;
    std::string form = "auto";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next     = [&]() -> std::string {
            if (++i == argc) throw std::invalid_argument("missing value for " + a);
            return argv[i];
        };
        if (a == "--tokens")
            tokens = parse_list(next());
        else if (a == "--mixes")
            mixes = std::stoi(next());
        else if (a == "--samples")
            samples = std::stoi(next());
        else if (a == "--down")
            down_q = parse_format(next());
        else if (a == "--up")
            up_q = parse_format(next());
        else if (a == "--linear")
            with_linear = true;
        else if (a == "--exact")
            exact = true;
        else if (a == "--prefill")
            prefill = true;
        else if (a == "--half")
            half = true;
        else if (a == "--form")
            form = next();
        else {
            std::printf(
                "usage: ninferno_qwen4_hc_bench [--tokens 1,2,4,8] [--mixes 83] "
                "[--down q8|q4k|q5k|q6k|bf16] [--up ...] [--samples N] [--linear] [--exact] "
                "[--prefill] [--half] "
                "[--form fused|int8|unfused]\n");
            return a == "--help" ? 0 : 2;
        }
    }
    const int max_t = *std::max_element(tokens.begin(), tokens.end());
    const ops::LinearPolicy policy =
        exact ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA8;
    const ops::ScopedInvariantRoutes routes(exact);
    const ops::ScopedPrefillRoutes prompt(prefill);
    std::vector<bench::RandomWeight> downs, ups;
    for (int m = 0; m < mixes; ++m) {
        downs.push_back(bench::random_weight(down_q, Lr + S, K, 11U + 2U * m));
        ups.push_back(bench::random_weight(up_q, K, Lr, 12U + 2U * m));
    }
    const double bytes    = weight_bytes(downs[0].weight) + weight_bytes(ups[0].weight);
    const double read_gbs = bench::device_roofs().read_gbs;

    std::vector<float> gamma_h(K, 1.0F / 64.0F);
    DeviceBuffer gamma(K * 4);
    gamma.copy_from_host(gamma_h.data(), gamma_h.size() * 4);
    // Each mix reads a residual last touched an L2 and more ago, as a model's does (its sublayer
    // runs between two mixes), and writes another: `pairs` of them in turn.
    const DType kept         = half ? DType::FP16 : DType::FP32;
    const std::size_t a_wide = dtype_size(kept);
    const auto pairs_of      = [&](int t) {
        const std::size_t bytes = std::size_t(K) * t * a_wide;
        return static_cast<int>(std::min<std::size_t>(mixes, 1 + device_class().l2_bytes / bytes));
    };
    std::size_t residual_bytes = 0;
    for (int t : tokens)
        residual_bytes = std::max(residual_bytes, std::size_t(K) * t * a_wide * 2 * pairs_of(t));
    DeviceBuffer res(residual_bytes), block(std::size_t(H) * max_t * 2);
    DeviceBuffer inj[2] = {DeviceBuffer(std::size_t(S) * max_t * 4),
                           DeviceBuffer(std::size_t(S) * max_t * 4)};
    DeviceBuffer mixed(std::size_t(H) * max_t * 2), lin_out(std::size_t(K) * max_t * 2);
    res.fill(0);
    block.fill(0);
    inj[0].fill(0);
    inj[1].fill(0);
    mixed.fill(0);
    const ops::Qwen4HcMixWeights bound{Tensor{}, downs[0].weight, ups[0].weight};
    std::size_t workspace = 0;
    for (const auto f : {ops::detail::Qwen4HcForm::Fused, ops::detail::Qwen4HcForm::Int8,
                         ops::detail::Qwen4HcForm::Unfused}) {
        workspace = std::max(
            workspace, ops::detail::qwen4_hc_form_workspace_bytes(f, H, bound, policy, max_t));
    }
    DeviceArena arena(workspace + (std::size_t(64) << 20));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");

    std::printf("qwen4_hc_bench: %d mixes, down %s, up %s, %.3f MB weights a mix, %.1f GB/s read "
                "(%s)\n",
                mixes, ninferno::format_facts(down_q).name.data(),
                ninferno::format_facts(up_q).name.data(), bytes / 1e6, read_gbs,
                bench::device_roofs().gpu_class);
    for (int t : tokens) {
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        for (int m = 0; m < mixes; ++m) {
            const std::size_t one = std::size_t(K) * t * a_wide;
            char* pair            = static_cast<char*>(res.p) + one * 2 * (m % pairs_of(t));
            ops::Qwen4HcEntryInputs e{ops::Qwen4HcEntry::Combine, Tensor(pair, kept, {K, t}),
                                      Tensor(block.p, DType::BF16, {H, t}),
                                      Tensor(inj[m & 1].p, DType::FP32, {S, t})};
            ops::Qwen4HcMixOutputs o{Tensor(pair + one, kept, {K, t}),
                                     Tensor(mixed.p, DType::BF16, {H, t}),
                                     Tensor(inj[(m + 1) & 1].p, DType::FP32, {S, t})};
            ops::Qwen4HcMixWeights w{Tensor(gamma.p, DType::FP32, {K}), downs[m].weight,
                                     ups[m].weight};
            const auto f = form == "fused"     ? ops::detail::Qwen4HcForm::Fused
                           : form == "int8"    ? ops::detail::Qwen4HcForm::Int8
                           : form == "unfused" ? ops::detail::Qwen4HcForm::Unfused
                                               : ops::detail::qwen4_hc_form(w, policy, t);
            ops::detail::qwen4_hc_mix_form(f, e, w, 1e-6F, policy, o, arena, stream);
        }
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        cudaGraphExec_t exec;
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        const double ms       = time_graph(exec, stream, samples);
        const double bound_us = bytes / (read_gbs * 1e3);
        std::printf("%s T=%d chain %.1f us, %.2f us a mix (DRAM bound %.2f us a mix, %.0f%%), "
                    "%.0f GB/s\n",
                    form.c_str(), t, ms * 1e3, ms * 1e3 / mixes, bound_us,
                    100.0 * bound_us / (ms * 1e3 / mixes), bytes * mixes / (ms * 1e6));
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        if (with_linear) {
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
            for (int m = 0; m < mixes; ++m) {
                Tensor x(lin_out.p, DType::BF16, {K, t}), y(mixed.p, DType::BF16, {Lr + S, t});
                ops::linear(x, downs[m].weight, y, policy, arena, stream);
                Tensor lo(mixed.p, DType::BF16, {Lr, t}), g(lin_out.p, DType::BF16, {K, t});
                ops::linear(lo, ups[m].weight, g, policy, arena, stream);
            }
            check(cudaStreamEndCapture(stream, &graph), "end capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            const double lms = time_graph(exec, stream, samples);
            std::printf("T=%d linear(down)+linear(up) chain %.1f us, %.2f us a mix\n", t, lms * 1e3,
                        lms * 1e3 / mixes);
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
    }
    cudaStreamDestroy(stream);
    return 0;
}
