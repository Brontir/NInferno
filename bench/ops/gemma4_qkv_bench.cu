// The preparation of Gemma 4's Q, K and V (gemma4_qkv_prepare into a layer's cache) by the storage
// of its rows: BF16, one byte a value, and one byte in the Walsh-Hadamard basis (Gemma4KvLayer's
// `turned`). A graph of 48 calls, as many as Gemma 4 12B's layers; the time of one.
#include "ninferno/ops/gemma4_fused.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include "ninferno_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace ninferno;

namespace {

constexpr int kCalls = 48;

struct Geometry {
    const char* name;
    int head_dim, q_heads, kv_heads, rotary_pairs;
};

constexpr Geometry kGeometries[] = {{"12B, 26B sliding", 256, 16, 8, 128},
                                    {"12B full", 512, 16, 1, 64},
                                    {"31B sliding", 256, 32, 16, 128},
                                    {"31B full", 512, 32, 4, 64}};

enum class Rows { Bf16, OneByte, Turned };

double microseconds(const Geometry& g, int tokens, Rows rows) {
    const int d         = g.head_dim;
    const auto values   = [&](int heads) { return static_cast<std::size_t>(d) * heads * tokens; };
    DeviceBuffer q_src  = bench::make_bf16(values(g.q_heads), 1);
    DeviceBuffer k_src  = bench::make_bf16(values(g.kv_heads), 2);
    DeviceBuffer v_src  = bench::make_bf16(values(g.kv_heads), 3);
    DeviceBuffer weight = bench::make_bf16(d, 4, 0.9F, 1.1F);
    DeviceBuffer q_out(values(g.q_heads) * 2);
    DeviceBuffer k(values(g.kv_heads) * 2), v(values(g.kv_heads) * 2);
    DeviceBuffer k_scale(sizeof(float) * g.kv_heads * tokens), v_scale(k_scale.bytes);
    DeviceBuffer positions(sizeof(std::int32_t) * tokens);
    std::vector<std::int32_t> at(tokens);
    for (int t = 0; t < tokens; ++t) { at[t] = 5000 + t; }
    CUDA_CHECK(cudaMemcpy(positions.p, at.data(), positions.bytes, cudaMemcpyHostToDevice));
    ops::Gemma4KvLayer cache;
    const DType dtype = rows == Rows::Bf16 ? DType::BF16 : ops::kGemma4RowDtype;
    cache.k           = Tensor(k.p, dtype, {d, tokens, g.kv_heads});
    cache.v           = Tensor(v.p, dtype, {d, tokens, g.kv_heads});
    cache.turned      = rows == Rows::Turned;
    if (rows != Rows::Bf16) {
        cache.k_scale = Tensor(k_scale.p, DType::FP32, {tokens, g.kv_heads});
        cache.v_scale = Tensor(v_scale.p, DType::FP32, {tokens, g.kv_heads});
    }
    const Tensor norm(weight.p, DType::BF16, {d});
    const Tensor pos(positions.p, DType::I32, {tokens});
    Tensor q(q_out.p, DType::BF16, {d, g.q_heads, tokens});
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kCalls; ++i) {
        ops::gemma4_qkv_prepare(Tensor(q_src.p, DType::BF16, {d * g.q_heads, tokens}),
                                Tensor(k_src.p, DType::BF16, {d * g.kv_heads, tokens}),
                                Tensor(v_src.p, DType::BF16, {d * g.kv_heads, tokens}), d, norm,
                                norm, 1e-6F, pos, 1e6F, g.rotary_pairs, q, cache, stream);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    cudaEvent_t begin = nullptr, end = nullptr;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    std::vector<float> times;
    for (int i = 0; i < 40; ++i) {
        CUDA_CHECK(cudaEventRecord(begin, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        if (i >= 10) { times.push_back(ms); }
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
    return times[times.size() / 2] * 1e3 / kCalls;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> widths{1, 2, 4, 8, 40, 1024};
    if (argc > 1) {
        widths.clear();
        for (int i = 1; i < argc; ++i) { widths.push_back(std::max(1, std::atoi(argv[i]))); }
    }
    std::printf("gemma4_qkv_prepare, us a call: BF16 rows, one-byte rows, turned one-byte rows\n");
    for (const Geometry& g : kGeometries) {
        for (const int t : widths) {
            const double plain = microseconds(g, t, Rows::Bf16);
            const double bytes = microseconds(g, t, Rows::OneByte);
            const double turn  = microseconds(g, t, Rows::Turned);
            std::printf("%-17s T=%-5d %8.2f %8.2f %8.2f  %+.2f us\n", g.name, t, plain, bytes, turn,
                        turn - bytes);
        }
    }
    return 0;
}
