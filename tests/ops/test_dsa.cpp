// DSA Ops (ninferno/ops/dsa.h, #1608) against FP64 references on the host: the indexer keys
// (LayerNorm with bias), each column's key set (a valid top-k: size, increasing order, and no
// unselected key scoring above a selected one beyond rounding; every key while the column sees
// at most top_k), and multi-query attention over the set. Slot storage, two batch rows.
#include "core/arena.h"
#include "core/device.h"
#include "ninferno/ops/dsa.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr int kIx = 128, kD = 256, kHix = 4, kHq = 16;
int failures = 0;

void check(bool ok, const char* what, int a = 0, int b = 0) {
    if (!ok) {
        ++failures;
        if (failures < 20) std::printf("FAIL %s (%d, %d)\n", what, a, b);
    }
}

std::vector<float> randoms(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

// The value of one row code (the build's codec: INT8, or E4M3 without NaN codes), unscaled.
double code_value(std::uint8_t c) {
    if (ops::kGemma4RowInt8) return static_cast<double>(static_cast<std::int8_t>(c));
    const int sign = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return sign ? -v : v;
}

// Random one-byte KV rows of D codes with a scale a row: the codes, the scales and the values
// they stand for.
struct CodedRows {
    std::vector<std::uint8_t> codes;
    std::vector<float> scales;
    std::vector<float> values;
};

CodedRows coded_rows(std::size_t rows, std::uint32_t seed) {
    std::mt19937 rng(seed);
    CodedRows out;
    out.codes.resize(rows * kD);
    out.scales.resize(rows);
    out.values.resize(rows * kD);
    std::uniform_real_distribution<float> scale(0.002F, 0.02F);
    for (std::size_t r = 0; r < rows; ++r) {
        out.scales[r] = scale(rng);
        for (int d = 0; d < kD; ++d) {
            std::uint8_t c = 0;
            if (ops::kGemma4RowInt8) {
                c = static_cast<std::uint8_t>(static_cast<std::int8_t>(int(rng() % 255) - 127));
            } else {
                do { c = static_cast<std::uint8_t>(rng() & 0xF7U); } while ((c & 0x7F) == 0x77);
            }
            out.codes[r * kD + d]  = c;
            out.values[r * kD + d] = float(code_value(c) * out.scales[r]);
        }
    }
    return out;
}

// One case: B rows of `keys` positions each; W query columns a row at the last W positions.
// coded: the attention reads one-byte row codes (--kv-dtype fp8).
void run_case(int keys, int width, int top_k, std::uint32_t seed, bool coded = false,
              int heads = kHq, bool flat = false, int ix_heads = kHix) {
    constexpr int kBatch = 2;
    const int t          = width * kBatch;
    const int capacity   = keys;
    // Indexer keys of every position, written by the Op from raw keys.
    const auto raw = randoms(std::size_t(kIx) * keys * kBatch, seed, -2.0F, 2.0F);
    const auto nw  = randoms(kIx, seed + 1, 0.5F, 1.5F);
    const auto nb  = randoms(kIx, seed + 2, -0.2F, 0.2F);
    std::vector<int> all_pos(std::size_t(keys) * kBatch);
    for (int b = 0; b < kBatch; ++b)
        for (int p = 0; p < keys; ++p) all_pos[std::size_t(b) * keys + p] = p;
    DeviceBuffer d_raw = to_device_bf16(raw), d_nw = to_device_bf16(nw), d_nb = to_device_bf16(nb);
    DeviceBuffer d_all = to_device_i32(all_pos);
    DeviceBuffer d_keys(std::size_t(kIx) * capacity * kBatch * 2);
    std::vector<int> bind = {0, 1};
    DeviceBuffer d_rows   = to_device_i32(bind);
    ops::DsaIndexCache cache;
    cache.keys = Tensor(d_keys.p, DType::BF16, {kIx, capacity, 1, kBatch});
    cache.rows = Tensor(d_rows.p, DType::I32, {kBatch});
    ops::dsa_index_keys(Tensor(d_raw.p, DType::BF16, {kIx, keys * kBatch}),
                        Tensor(d_nw.p, DType::BF16, {kIx}), Tensor(d_nb.p, DType::BF16, {kIx}),
                        1e-6F, Tensor(d_all.p, DType::I32, {keys * kBatch}), kBatch, cache,
                        nullptr);
    cuda_synchronize();
    const auto keys_got = from_device_bf16(d_keys, std::size_t(kIx) * capacity * kBatch);
    for (int b = 0; b < kBatch; ++b) {
        for (int p = 0; p < keys; ++p) {
            const float* x = raw.data() + (std::size_t(b) * keys + p) * kIx;
            double mean = 0, var = 0;
            for (int d = 0; d < kIx; ++d) mean += x[d];
            mean /= kIx;
            for (int d = 0; d < kIx; ++d) var += (x[d] - mean) * (x[d] - mean);
            var /= kIx;
            for (int d = 0; d < kIx; ++d) {
                const double want = (x[d] - mean) / std::sqrt(var + 1e-6) * nw[d] + nb[d];
                const double got  = keys_got[(std::size_t(b) * capacity + p) * kIx + d];
                check(std::abs(got - want) <= 1e-2 * std::max(1.0, std::abs(want)), "key", p, d);
            }
        }
    }
    // Selection.
    const auto q = randoms(std::size_t(kIx) * ix_heads * t, seed + 3, -1.0F, 1.0F);
    auto hw      = randoms(std::size_t(ix_heads) * t, seed + 4, -1.0F, 1.0F);
    if (flat) std::fill(hw.begin(), hw.end(), 0.0F);
    std::vector<int> pos(t);
    for (int c = 0; c < t; ++c) pos[c] = keys - width + c % width;
    DeviceBuffer d_q = to_device_bf16(q), d_hw = to_device_bf16(hw), d_pos = to_device_i32(pos);
    DeviceBuffer d_idx(std::size_t(top_k) * t * 4), d_cnt(std::size_t(t) * 4);
    Tensor idx(d_idx.p, DType::I32, {top_k, t}), cnt(d_cnt.p, DType::I32, {t});
    const float scale = 1.0F / std::sqrt(float(kIx)) / std::sqrt(float(ix_heads));
    DeviceArena arena(ops::dsa_select_workspace_bytes(keys, t) + (1 << 20));
    ops::dsa_select(Tensor(d_q.p, DType::BF16, {kIx, ix_heads, t}),
                    Tensor(d_hw.p, DType::BF16, {ix_heads, t}), scale,
                    Tensor(d_pos.p, DType::I32, {t}), kBatch, cache, top_k, keys, arena, idx, cnt,
                    nullptr);
    cuda_synchronize();
    const auto sel    = from_device_i32(d_idx, std::size_t(top_k) * t);
    const auto counts = from_device_i32(d_cnt, t);
    for (int c = 0; c < t; ++c) {
        const int b = c / width, n = pos[c] + 1;
        std::vector<double> score(n);
        double big = 0;
        for (int s = 0; s < n; ++s) {
            double sum = 0;
            for (int h = 0; h < ix_heads; ++h) {
                double dot = 0;
                for (int d = 0; d < kIx; ++d) {
                    dot += double(q[(std::size_t(c) * ix_heads + h) * kIx + d]) *
                           keys_got[(std::size_t(b) * capacity + s) * kIx + d];
                }
                sum += scale * hw[std::size_t(c) * ix_heads + h] * std::max(dot, 0.0);
            }
            score[s] = sum;
            big      = std::max(big, std::abs(sum));
        }
        const int want_count = std::min(n, top_k);
        check(counts[c] == want_count, "count", c, counts[c]);
        std::vector<char> in(n, 0);
        int prev = -1;
        for (int i = 0; i < top_k; ++i) {
            const int s = sel[std::size_t(c) * top_k + i];
            if (i < want_count) {
                if (flat) check(s == i, "lowest tied positions", c, s);
                check(s > prev && s < n, "set order", c, s);
                if (s >= 0 && s < n) in[s] = 1;
                prev = s;
            } else {
                check(s == -1, "padding", c, s);
            }
        }
        if (n <= top_k) continue;
        double lowest_in = INFINITY, highest_out = -INFINITY;
        for (int s = 0; s < n; ++s) {
            if (in[s])
                lowest_in = std::min(lowest_in, score[s]);
            else
                highest_out = std::max(highest_out, score[s]);
        }
        check(highest_out <= lowest_in + 1e-5 * std::max(big, 1.0), "top-k", c, 0);
    }
    // Attention over the selected keys.
    const std::size_t kv_rows = std::size_t(capacity) * kBatch;
    const CodedRows ck        = coded ? coded_rows(kv_rows, seed + 8) : CodedRows{};
    const CodedRows cv        = coded ? coded_rows(kv_rows, seed + 9) : CodedRows{};
    const auto kv_k           = coded ? ck.values : randoms(kD * kv_rows, seed + 5, -1.0F, 1.0F);
    const auto kv_v           = coded ? cv.values : randoms(kD * kv_rows, seed + 6, -1.0F, 1.0F);
    const auto qa             = randoms(std::size_t(kD) * heads * t, seed + 7, -1.0F, 1.0F);
    DeviceBuffer d_k          = coded ? to_device(ck.codes) : to_device_bf16(kv_k);
    DeviceBuffer d_v          = coded ? to_device(cv.codes) : to_device_bf16(kv_v);
    DeviceBuffer d_ks         = coded ? to_device_f32(ck.scales) : DeviceBuffer();
    DeviceBuffer d_vs         = coded ? to_device_f32(cv.scales) : DeviceBuffer();
    DeviceBuffer d_qa         = to_device_bf16(qa);
    DeviceBuffer d_out(std::size_t(kD) * heads * t * 2);
    ops::Gemma4KvLayer kv;
    const DType plane = coded ? ops::kGemma4RowDtype : DType::BF16;
    kv.k              = Tensor(d_k.p, plane, {kD, capacity, 1, kBatch});
    kv.v              = Tensor(d_v.p, plane, {kD, capacity, 1, kBatch});
    kv.rows           = Tensor(d_rows.p, DType::I32, {kBatch});
    if (coded) {
        kv.k_scale = Tensor(d_ks.p, DType::FP32, {capacity, 1, kBatch});
        kv.v_scale = Tensor(d_vs.p, DType::FP32, {capacity, 1, kBatch});
    }
    Tensor out(d_out.p, DType::BF16, {kD, heads, t});
    const float attn_scale = 0.0625F;
    DeviceArena attn_arena(ops::dsa_sparse_attention_workspace_bytes(t, heads) + (1 << 20));
    ops::dsa_sparse_attention(Tensor(d_qa.p, DType::BF16, {kD, heads, t}), kv, kBatch, idx, cnt,
                              attn_scale, attn_arena, out, nullptr);
    cuda_synchronize();
    const auto got = from_device_bf16(d_out, std::size_t(kD) * heads * t);
    for (int c = 0; c < t; ++c) {
        const int b = c / width;
        for (int h = 0; h < heads; ++h) {
            std::vector<double> logit(counts[c]);
            double mx = -INFINITY;
            for (int i = 0; i < counts[c]; ++i) {
                const int s = sel[std::size_t(c) * top_k + i];
                double dot  = 0;
                for (int d = 0; d < kD; ++d) {
                    dot += double(qa[(std::size_t(c) * heads + h) * kD + d]) *
                           kv_k[(std::size_t(b) * capacity + s) * kD + d];
                }
                logit[i] = attn_scale * dot;
                mx       = std::max(mx, logit[i]);
            }
            double den = 0;
            for (auto& l : logit) den += (l = std::exp(l - mx));
            for (int d = 0; d < kD; ++d) {
                double y = 0;
                for (int i = 0; i < counts[c]; ++i) {
                    const int s = sel[std::size_t(c) * top_k + i];
                    y += logit[i] * kv_v[(std::size_t(b) * capacity + s) * kD + d];
                }
                y /= den;
                const double g = got[(std::size_t(c) * heads + h) * kD + d];
                check(std::abs(g - y) <= 1e-2 + 1e-2 * std::abs(y), "attention", c, d);
            }
        }
    }
    std::printf("dsa keys %d width %d top_k %d%s: %s\n", keys, width, top_k,
                coded ? " (one-byte KV rows)" : "", failures == 0 ? "ok" : "FAILED");
}

void test_paired_index() {
    constexpr int h = 2688, t = 6, batch = 2;
    const auto x = randoms(h * t, 821, -1, 1), k = randoms(kIx * t, 822, -1, 1);
    const auto w = randoms(h, 823, 0.5F, 1.5F), b = randoms(h, 824, -0.25F, 0.25F);
    auto dx = to_device_bf16(x), dk = to_device_bf16(k), dw = to_device_bf16(w),
         db  = to_device_bf16(b);
    auto row = to_device_i32({1, 0}), pos = to_device_i32({0, 1, 2, 0, 1, 2}),
         valid = to_device_i32({1, 3});
    auto keys  = to_device_bf16(std::vector<float>(kIx * t, 7.0F));
    DeviceBuffer result(h * t * 2);
    Tensor tx(dx.p, DType::BF16, {h, t}), tk(dk.p, DType::BF16, {kIx, t});
    Tensor tw(dw.p, DType::BF16, {h}), tb(db.p, DType::BF16, {h});
    Tensor positions(pos.p, DType::I32, {t}), out(result.p, DType::BF16, {h, t});
    ops::DsaIndexCache cache;
    cache.keys   = Tensor(keys.p, DType::BF16, {kIx, 3, 1, batch});
    cache.rows   = Tensor(row.p, DType::I32, {batch});
    cache.stored = Tensor(valid.p, DType::I32, {batch});
    check(ops::try_dsa_prepare_index(tk, tw.slice(0, 0, kIx), tb.slice(0, 0, kIx), 1e-6F, positions,
                                     batch, cache, {tx, tw, tb, out}, nullptr),
          "paired call");
    cuda_synchronize();
    auto expected = [&](const float* a, int width, const double* y) {
        double sum = 0, sq = 0;
        for (int i = 0; i < width; ++i) {
            sum += a[i];
            sq += double(a[i]) * a[i];
        }
        const double mean = sum / width, inv = 1.0 / std::sqrt(sq / width - mean * mean + 1e-6);
        for (int i = 0; i < width; ++i) {
            const auto v = (double(a[i]) - mean) * inv * w[i] + b[i];
            check(std::abs(v - y[i]) <= 1.e-2 * std::max(1.0, std::abs(v)), "paired index", width,
                  i);
        }
    };
    auto normed = from_device_bf16(result, h * t), cache_rows = from_device_bf16(keys, kIx * t);
    for (int j = 0; j < t; ++j) {
        expected(x.data() + j * h, h, normed.data() + j * h);
        const double* dest = cache_rows.data() + ((j + 3) % 6) * kIx;
        if (j == 1 || j == 2) {
            for (int i = 0; i < kIx; ++i) check(dest[i] == 7.0, "masked key", j, i);
        } else {
            expected(k.data() + j * kIx, kIx, dest);
        }
    }
}

// The mean time of a CUDA Graph of fn's launches (as a round runs them), the first `skip` of them
// disabled. Every run starts with a cold L2, as between two attention layers of a step.
template <typename F>
float graph_us(F&& fn, int skip = 0) {
    DeviceBuffer flush(std::size_t(128) << 20);
    cudaStream_t stream;
    cuda_check(cudaStreamCreate(&stream), "stream");
    fn(stream);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "capture");
    fn(stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    std::size_t count = 1;
    cudaGraphNode_t node{};
    cuda_check(cudaGraphGetRootNodes(graph, &node, &count), "root");
    for (int i = 0; i < skip; ++i) {
        cuda_check(cudaGraphNodeSetEnabled(exec, node, 0), "disable");
        count = 1;
        cudaGraphNode_t next{};
        cuda_check(cudaGraphNodeGetDependentNodes(node, &next, nullptr, &count), "next");
        node = next;
    }
    cudaEvent_t a, b;
    cuda_check(cudaEventCreate(&a), "event");
    cuda_check(cudaEventCreate(&b), "event");
    constexpr int kRuns = 60;
    std::vector<float> us;
    for (int i = 0; i < kRuns; ++i) {
        cuda_check(cudaMemsetAsync(flush.p, i & 0xff, flush.bytes, stream), "flush");
        cuda_check(cudaEventRecord(a, stream), "record");
        cuda_check(cudaGraphLaunch(exec, stream), "launch");
        cuda_check(cudaEventRecord(b, stream), "record");
        cuda_check(cudaEventSynchronize(b), "wait");
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        us.push_back(ms * 1000.0F);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    std::nth_element(us.begin(), us.begin() + kRuns / 2, us.end());
    return us[kRuns / 2];
}

// --bench: the times of the selection, of dsa_select with its scores, and of a layer's whole DSA
// (keys, selection, attention) for the last `width` columns of a sequence of `keys` positions under
// a promise of `promise` keys.
void bench_case(int keys, int width, int promise) {
    constexpr int kTopK = 2048;
    const std::size_t rows = promise;
    const auto fill        = [](DeviceBuffer& b, std::uint32_t seed) {
        // A repeated random block: the reads and the spread of the scores are what is timed.
        const auto block = randoms((std::size_t(1) << 20) + 4099, seed, -1.0F, 1.0F);
        std::vector<std::uint16_t> bits(b.bytes / 2);
        for (std::size_t i = 0; i < bits.size(); ++i) {
            bits[i] = f32_to_bf16(block[i % block.size()]);
        }
        cuda_check(cudaMemcpy(b.p, bits.data(), b.bytes, cudaMemcpyHostToDevice), "fill");
    };
    DeviceBuffer d_keys(rows * kIx * 2), d_k(rows * kD * 2), d_v(rows * kD * 2);
    fill(d_keys, 1);
    fill(d_k, 2);
    fill(d_v, 3);
    std::vector<int> pos(width);
    for (int c = 0; c < width; ++c) pos[c] = keys - width + c;
    DeviceBuffer d_pos = to_device_i32(pos);
    DeviceBuffer d_raw = to_device_bf16(randoms(std::size_t(kIx) * width, 4, -1.0F, 1.0F));
    DeviceBuffer d_nw  = to_device_bf16(randoms(kIx, 5, 0.5F, 1.5F));
    DeviceBuffer d_nb  = to_device_bf16(randoms(kIx, 6, -0.2F, 0.2F));
    DeviceBuffer d_q   = to_device_bf16(randoms(std::size_t(kIx) * kHix * width, 7, -1.0F, 1.0F));
    DeviceBuffer d_hw  = to_device_bf16(randoms(std::size_t(kHix) * width, 8, 0.1F, 1.0F));
    DeviceBuffer d_qa  = to_device_bf16(randoms(std::size_t(kD) * kHq * width, 9, -1.0F, 1.0F));
    DeviceBuffer d_out(std::size_t(kD) * kHq * width * 2), d_idx(std::size_t(kTopK) * width * 4),
        d_cnt(std::size_t(width) * 4);
    ops::DsaIndexCache cache;
    cache.keys = Tensor(d_keys.p, DType::BF16, {kIx, promise});
    ops::Gemma4KvLayer kv;
    kv.k = Tensor(d_k.p, DType::BF16, {kD, promise});
    kv.v = Tensor(d_v.p, DType::BF16, {kD, promise});
    Tensor idx(d_idx.p, DType::I32, {kTopK, width}), cnt(d_cnt.p, DType::I32, {width}),
        out(d_out.p, DType::BF16, {kD, kHq, width});
    const Tensor positions(d_pos.p, DType::I32, {width});
    DeviceArena arena(ops::dsa_select_workspace_bytes(promise, width) +
                      ops::dsa_sparse_attention_workspace_bytes(width, kHq) + (1 << 20));
    const auto select = [&](cudaStream_t s) {
        ops::dsa_select(Tensor(d_q.p, DType::BF16, {kIx, kHix, width}),
                        Tensor(d_hw.p, DType::BF16, {kHix, width}), 0.044F, positions, 1, cache,
                        kTopK, promise, arena, idx, cnt, s);
    };
    const auto step = [&](cudaStream_t s) {
        ops::dsa_index_keys(Tensor(d_raw.p, DType::BF16, {kIx, width}),
                            Tensor(d_nw.p, DType::BF16, {kIx}), Tensor(d_nb.p, DType::BF16, {kIx}),
                            1e-6F, positions, 1, cache, s);
        select(s);
        ops::dsa_sparse_attention(Tensor(d_qa.p, DType::BF16, {kD, kHq, width}), kv, 1, idx, cnt,
                                  0.0625F, arena, out, s);
    };
    const float t_step = graph_us(step), t_both = graph_us(select), t_select = graph_us(select, 1);
    std::uint64_t sum = 1469598103934665603ULL; // the sets, to compare two builds
    for (int i : from_device_i32(d_idx, std::size_t(kTopK) * width)) {
        sum = (sum ^ static_cast<std::uint32_t>(i)) * 1099511628211ULL;
    }
    std::printf("bench keys %6d of %6d T %2d: selection %7.1f us, with scores %7.1f us, step %7.1f "
                "us, sets %016llx\n",
                keys, promise, width, t_select, t_both, t_step,
                static_cast<unsigned long long>(sum));
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) return 0;
    if (argc > 1 && std::string_view(argv[1]) == "--bench") {
        // --bench [KEYS T [PROMISE]]
        if (argc >= 4) {
            const int keys = std::atoi(argv[2]);
            bench_case(keys, std::atoi(argv[3]), argc >= 5 ? std::atoi(argv[4]) : keys);
            return 0;
        }
        for (const int keys : {4096, 16384, 66000, 130000, 240000}) {
            for (const int width : {1, 4, 8, 16}) bench_case(keys, width, keys);
        }
        return 0;
    }
    test_paired_index();
    run_case(40, 3, 64, 11U);       // every column sees at most top_k keys: all of them
    run_case(65, 1, 64, 13U);       // one key beyond the selection threshold
    run_case(4097, 2, 2049, 29U, false, kHq, true); // ties spanning five tiles
    run_case(1025, 2, 1, 17U);                      // a single winner across tiles
    run_case(700, 3, 64, 21U);      // top 64 of 698..700
    run_case(4096, 3, 2048, 151U);
    run_case(8192, 2, 2048, 157U);
    run_case(8193, 2, 2048, 163U, false, kHq, true);
    run_case(3000, 2, 2048, 31U);   // the model's top_k, a column's keys over several blocks
    run_case(2500, 200, 2048, 41U); // a prefill-wide call: groups of columns, one block a column
    run_case(3000, 2, 2048, 51U, true); // --kv-dtype fp8: the build's one-byte row codes
    run_case(537, 11, 64, 119U, false, kHq, false, 8);
    run_case(537, 9, 64, 111U, false, kHq, false, 2);
    run_case(537, 23, 64, 124U, false, kHq, false, 1);
    run_case(537, 7, 64, 110U, false, kHq, false, 3);
    run_case(73, 1, 64, 61U, false, 1); // single-head fallback
    run_case(79, 3, 64, 62U, false, 3); // partial head tile
    run_case(57, 2, 17, 63U, true, 7);
    // Two rows straddle the warp-per-column threshold and leave a partial block.
    run_case(1023, 2, 64, 90U);
    run_case(1024, 2, 64, 91U);
    run_case(1025, 2, 64, 92U);
    // First selected row on the next 32-entry gather tile.
    run_case(891, 5, 545, 61U);
    run_case(891, 5, 545, 71U, true);
    run_case(537, 16, 64, 117U, false, kHq, false, 1);
    run_case(537, 8, 64, 110U, false, kHq, false, 2);
    run_case(537, 4, 64, 108U, false, kHq, false, 4);
    run_case(537, 2, 64, 110U, false, kHq, false, 8);
    run_case(537, 3, 64, 111U, false, kHq, false, 8);
    // Two sequences, one partial key tile and a grid just past the expansion limit.
    run_case(397, 1, 64, 151U, false, kHq, false, 8);
    run_case(4097, 2, 64, 152U, false, kHq, false, 8);
    // The fourth group of probability rows starts at head 13.
    run_case(1300, 3, 1024, 72U, false, 12);
    run_case(1300, 3, 1024, 73U, false, 13);
    run_case(1300, 3, 1024, 74U, true, 15);
    // One head in the second half of a tile. Both direct and split writes.
    run_case(391, 192, 32, 75U, false, 9);
    run_case(391, 2, 32, 76U, true, 9);
    if (failures != 0) {
        std::printf("dsa: %d failures\n", failures);
        return 1;
    }
    std::cout << "dsa: all checks passed\n";
    return 0;
}
