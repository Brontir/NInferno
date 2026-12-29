// Times inkling2_attention at the shapes of Inkling 2 Mini: a full layer's call over KEYS keys and
// a sliding one's over its window. ninferno_inkling2_attention_bench [--tokens T,T,...] [--keys
// N,...]
#include "ninferno/ops/inkling2.h"
#include "ninferno_bench_common.h"

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::bench;

namespace {

constexpr int kDim = 128, kRel = 16, kHeads = 24, kKeyHeads = 8, kWindow = 1024;

std::vector<int> list(const char* raw) {
    std::vector<int> out;
    std::stringstream in(raw);
    for (std::string item; std::getline(in, item, ',');) { out.push_back(std::stoi(item)); }
    return out;
}

void run(int tokens, int keys, int window) {
    const int rows = window ? window + tokens - 1 : keys;
    auto k         = make_bf16(std::size_t(kDim) * rows * kKeyHeads, 1U);
    auto v         = make_bf16(std::size_t(kDim) * rows * kKeyHeads, 2U);
    auto q         = make_bf16(std::size_t(kDim) * kHeads * tokens, 3U);
    auto r         = make_bf16(std::size_t(kRel) * kHeads * tokens, 4U);
    auto sink      = make_bf16(std::size_t(kHeads) * tokens, 5U);
    DeviceBuffer bias(std::size_t(kRel) * kWindow * 4), at(std::size_t(tokens) * 4);
    CUDA_CHECK(cudaMemset(bias.p, 0, std::size_t(kRel) * kWindow * 4));
    std::vector<std::int32_t> positions;
    for (int t = 0; t < tokens; ++t) { positions.push_back(keys - tokens + t); }
    CUDA_CHECK(cudaMemcpy(at.p, positions.data(), positions.size() * 4, cudaMemcpyHostToDevice));
    DeviceBuffer to(std::size_t(kDim) * kHeads * tokens * 2);
    ops::Gemma4KvLayer cache;
    cache.k                 = Tensor(k.p, DType::BF16, {kDim, rows, kKeyHeads});
    cache.v                 = Tensor(v.p, DType::BF16, {kDim, rows, kKeyHeads});
    cache.window            = window;
    const std::size_t bytes = ops::inkling2_attention_scratch_bytes(kHeads, kKeyHeads, tokens);
    DeviceBuffer partials(std::max<std::size_t>(bytes, 4));
    const Tensor scratch =
        bytes ? Tensor(partials.p, DType::FP32, {static_cast<std::int32_t>(bytes / 4)}) : Tensor{};
    Tensor out(to.p, DType::BF16, {kDim, kHeads, tokens, 1});
    const Result result = bench_loop(
        [&](cudaStream_t stream) {
            ops::inkling2_attention(Tensor(q.p, DType::BF16, {kDim, kHeads, tokens, 1}),
                                    Tensor(r.p, DType::BF16, {kRel, kHeads, tokens, 1}),
                                    Tensor(sink.p, DType::BF16, {kHeads, tokens, 1}),
                                    Tensor(bias.p, DType::FP32, {kRel, kWindow}), cache,
                                    Tensor(at.p, DType::I32, {tokens, 1}), kWindow, scratch, out,
                                    stream);
        },
        0.0, 3, 15, 60);
    double seen = 0;
    for (const int p : positions) { seen += window ? std::min(p + 1, window) : p + 1; }
    const double flop = seen * kHeads * kDim * 4;
    std::printf("%-7s T=%-5d keys=%-6d %9.1f us  %6.1f TFLOP/s\n", window ? "sliding" : "full",
                tokens, keys, result.median_us, flop / result.median_us * 1e-6);
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> tokens = {32, 128, 512, 2048}, keys = {2048, 8192, 32768};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "--tokens") { tokens = list(argv[i + 1]); }
        if (std::string(argv[i]) == "--keys") { keys = list(argv[i + 1]); }
    }
    for (const int t : tokens) {
        run(t, std::max(t, 2 * kWindow + t), kWindow);
        for (const int n : keys) {
            if (n >= t) { run(t, n, 0); }
        }
    }
    return 0;
}
