// DSA Ops (ninferno/ops/dsa.h, #1608) against FP64 references on the host: the indexer keys
// (LayerNorm with bias), each column's key set (a valid top-k: size, increasing order, and no
// unselected key scoring above a selected one beyond rounding; every key while the column sees
// at most top_k), and multi-query attention over the set. Slot storage, two batch rows.
#include "core/arena.h"
#include "core/device.h"
#include "ninferno/ops/dsa.h"
#include "ops/dsa/select_split.h"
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

void test_paired_index(int h) {
    constexpr int t = 6, batch = 2;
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

// The law of select_split.h: a short history or as many columns as SMs keep a block a column, a
// chunk is whole tiles, the chunks cover the promise, and an SM is given kDsaSplitMaxWaves at most.
void test_split_law() {
    check(ops::dsa_select_launches(16384, 1, 28, 75) == 6 &&
              ops::dsa_select_launches(16384, 1, 28, 80) == 2 &&
              ops::dsa_select_launches(16385, 1, 28, 89) == 6,
          "resident launch interval");
    for (const int sms : {5, 20, 28, 70, 128, 170}) {
        for (const int columns : {1, 2, 4, 7, 16, 32, 139}) {
            for (int keys = 1; keys <= 1 << 20; keys = keys * 3 / 2 + 1) {
                const auto s = ops::dsa_select_split(keys, columns, sms);
                check(s.chunks == 1 || keys > ops::kDsaSplitLaunchKeys, "a short split", keys, sms);
                check(ops::dsa_select_launches(keys, columns, sms) == (s.chunks == 1 ? 2 : 6),
                      "launches", keys, columns);
                if (s.chunks == 1) continue;
                check(s.keys % ops::kDsaChunkStep == 0 && s.keys >= ops::kDsaMinChunkKeys &&
                          std::int64_t{s.keys} * s.chunks >= keys &&
                          std::int64_t{s.keys} * (s.chunks - 1) < keys,
                      "chunks", keys, columns);
                check(s.chunks * columns <= sms * ops::kDsaSplitMaxWaves, "waves", keys, columns);
            }
        }
    }
    check(ops::dsa_select_split(66000, 1, 28).chunks == 17, "a chunk of the least keys");
    check(ops::dsa_select_split(240000, 4, 28).chunks == 7, "a block an SM");
    check(ops::dsa_select_split(16384, 16, 28).chunks == 1, "a short history of many columns");
    check(ops::dsa_select_split(240000, 28, 28).chunks == 1, "a column an SM");
}

enum class Scores { Spread, Few, Flat, Rising, Falling };

// Exact sets under a promise of `promise` keys: keys whose scores are exact in FP32, so the set is
// known on the host with its ties. One captured call of `batch` rows of `width` columns, replayed
// with the rows' ends moved over the borders of top_k and of the chunks.
void exact_case(int promise, int batch, int width, int top_k, Scores kind, int sms) {
    constexpr int kHeads = 2;
    const int t          = batch * width;
    const auto split = ops::dsa_select_split(promise, t, sms, device_class().compute_capability());
    // Head 0 reads channel 0, head 1 channel 1 with a weight of 2^-8: sixteen bits of score.
    std::vector<float> keys(std::size_t(kIx) * promise * batch);
    std::mt19937 rng(77);
    for (int b = 0; b < batch; ++b) {
        for (int p = 0; p < promise; ++p) {
            const int bits = kind == Scores::Spread ? int(rng() & 0xffff)
                             : kind == Scores::Few  ? int(rng() % 3) << 8
                             : kind == Scores::Flat ? 0x0101
                             : kind == Scores::Rising
                                 ? int(std::int64_t{p} * 0xffff / promise)
                                 : 0xffff - int(std::int64_t{p} * 0xffff / promise);
            float* key     = keys.data() + (std::size_t(b) * promise + p) * kIx;
            key[0]         = float(bits >> 8);
            key[1]         = float(bits & 0xff);
        }
    }
    std::vector<float> q(std::size_t(kIx) * kHeads * t), hw(std::size_t(kHeads) * t);
    for (int c = 0; c < t; ++c) {
        q[(std::size_t(c) * kHeads + 0) * kIx + 0] = 1.0F;
        q[(std::size_t(c) * kHeads + 1) * kIx + 1] = 1.0F;
        // Every third column's scores are negative, the order turned.
        hw[std::size_t(c) * kHeads]     = c % 3 == 2 ? -1.0F : 1.0F;
        hw[std::size_t(c) * kHeads + 1] = c % 3 == 2 ? -0.00390625F : 0.00390625F;
    }
    std::vector<int> bind(batch);
    for (int b = 0; b < batch; ++b) bind[b] = b;
    DeviceBuffer d_keys = to_device_bf16(keys), d_rows = to_device_i32(bind);
    DeviceBuffer d_q = to_device_bf16(q), d_hw = to_device_bf16(hw);
    DeviceBuffer d_pos(std::size_t(t) * 4), d_idx(std::size_t(top_k) * t * 4),
        d_cnt(std::size_t(t) * 4);
    ops::DsaIndexCache cache;
    cache.keys = Tensor(d_keys.p, DType::BF16, {kIx, promise, 1, batch});
    cache.rows = Tensor(d_rows.p, DType::I32, {batch});
    Tensor idx(d_idx.p, DType::I32, {top_k, t}), cnt(d_cnt.p, DType::I32, {t});
    DeviceArena arena(ops::dsa_select_workspace_bytes(promise, t));
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cuda_check(cudaStreamCreate(&stream), "stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "capture");
    ops::dsa_select(Tensor(d_q.p, DType::BF16, {kIx, kHeads, t}),
                    Tensor(d_hw.p, DType::BF16, {kHeads, t}), 1.0F,
                    Tensor(d_pos.p, DType::I32, {t}), batch, cache, top_k, promise, arena, idx, cnt,
                    stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    std::size_t nodes = 0;
    cuda_check(cudaGraphGetNodes(graph, nullptr, &nodes), "nodes");
    check(int(nodes) ==
              ops::dsa_select_launches(promise, t, sms, device_class().compute_capability()),
          "captured kernels", t, int(nodes));
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");

    const int before = failures;
    const int chunk  = split.keys;
    const std::vector<int> ends{promise,   top_k,         top_k + 1, chunk,       chunk + 1,
                                chunk - 1, 2 * chunk + 1, 5,         promise - 1, top_k - 1};
    for (std::size_t round = 0; round < ends.size(); round += batch == 1 ? 1 : 3) {
        std::vector<int> pos(t);
        for (int c = 0; c < t; ++c) {
            const int end = std::clamp(ends[(round + c / width) % ends.size()], width, promise);
            pos[c]        = end - width + c % width;
        }
        cuda_check(cudaMemcpy(d_pos.p, pos.data(), d_pos.bytes, cudaMemcpyHostToDevice), "ends");
        cuda_check(cudaMemset(d_idx.p, 0x55, d_idx.bytes), "guard");
        cuda_check(cudaGraphLaunch(exec, stream), "replay");
        cuda_synchronize(stream);
        const auto got  = from_device_i32(d_idx, std::size_t(top_k) * t);
        const auto size = from_device_i32(d_cnt, t);
        for (int c = 0; c < t; ++c) {
            const int n      = pos[c] + 1;
            const float* row = keys.data() + std::size_t(c / width) * promise * kIx;
            const float sign = c % 3 == 2 ? -1.0F : 1.0F;
            const auto score = [&](int p) {
                return sign * (row[std::size_t(p) * kIx] * 256.0F + row[std::size_t(p) * kIx + 1]);
            };
            std::vector<int> want(n);
            for (int p = 0; p < n; ++p) want[p] = p;
            std::stable_sort(want.begin(), want.end(),
                             [&](int a, int b) { return score(a) > score(b); });
            want.resize(std::min(n, top_k));
            std::sort(want.begin(), want.end());
            check(size[c] == int(want.size()), "exact count", c, size[c]);
            want.resize(top_k, -1);
            check(std::equal(want.begin(), want.end(), got.begin() + std::size_t(c) * top_k),
                  "exact set", c, n);
        }
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    std::printf("dsa exact sets promise %d batch %d width %d top_k %d scores %d, %d chunks: %s\n",
                promise, batch, width, top_k, int(kind), split.chunks,
                failures == before ? "ok" : "FAILED");
}

void test_exact_sets() {
    int device = 0, sms = 0;
    cuda_check(cudaGetDevice(&device), "device");
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SMs");
    for (const Scores kind :
         {Scores::Spread, Scores::Few, Scores::Flat, Scores::Rising, Scores::Falling}) {
        // The edge of the resident interval, with a final partial
        // stripe and whole stripes, and the next five-pass launch.
        exact_case(12289, 1, 1, 2048, kind, sms);
        exact_case(16384, 2, 1, 2048, kind, sms);
        exact_case(16385, 1, 1, 2048, kind, sms);
        exact_case(40000, 1, 1, 2048, kind, sms);
        exact_case(70001, 4, 4, 2048, kind, sms); // rows of unequal length, several blocks an SM
        exact_case(6000, 3, 1, 2048, kind, sms);  // a block a column
    }
    // One column per SM keeps the single-block path. Cross a 32K emission
    // boundary with ties between warps and a final run of just one key.
    exact_case(32769, 1, sms, 2048, Scores::Few, sms);
    exact_case(30000, 2, 3, 100, Scores::Few, sms);
    exact_case(150000, 1, 2, 2048, Scores::Spread, sms); // more chunks than warps on a large card
    exact_case(40000, 8, 5, 2048, Scores::Spread, sms);
}

// The median time of a CUDA Graph of fn's launches (as a round runs them), the first `skip` of them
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
#if CUDART_VERSION >= 13000 // the edges' data beside them
        cuda_check(cudaGraphNodeGetDependentNodes(node, &next, nullptr, &count), "next");
#else
        cuda_check(cudaGraphNodeGetDependentNodes(node, &next, &count), "next");
#endif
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
    constexpr int kTopK    = 2048;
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
    // Equal and ragged first merges in each bounded tree.
    for (int width : {2048, 2688, 4096, 4224, 6144, 8064, 8192}) test_paired_index(width);
    test_split_law();
    test_exact_sets();
    run_case(40, 3, 64, 11U);       // every column sees at most top_k keys: all of them
    run_case(65, 1, 64, 13U);       // one key beyond the selection threshold
    run_case(4097, 2, 2049, 29U, false, kHq, true); // ties spanning five tiles
    run_case(1025, 2, 1, 17U);                      // a single winner across tiles
    run_case(700, 3, 64, 21U);      // top 64 of 698..700
    // The top-k quota ends on either side of a warp boundary. Keep
    // positions stable across all tiles, including a one-key tail.
    run_case(6145, 1, 2079, 190U, false, kHq, true);
    run_case(6145, 1, 2081, 191U, false, kHq, true);
    run_case(24589, 1, 2081, 192U, false, kHq, true);
    // A cached row covers four or eight stripes per warp, and can
    // finish in the middle of the final stripe.
    run_case(3997, 3, 2048, 570U);
    run_case(4109, 3, 2048, 571U);
    run_case(8173, 3, 2048, 572U);
    run_case(4096, 3, 2048, 151U);
    run_case(8192, 2, 2048, 157U);
    run_case(8193, 2, 2048, 163U, false, kHq, true);
    // Two 16-row panels and a partial final page, for the pair
    // of key buffers on devices in the resident two-CTA band.
    run_case(13057, 5, 2048, 561U, false, kHq, false, 4);
    run_case(21913, 1, 2048, 562U, false, kHq, true, 8);
    run_case(24000, 2, 2048, 33U); // a column's scores over several blocks
    // A three-digit signed stream, an equal bucket, then small-rank fallback.
    run_case(9787, 3, 2049, 601U, false, kHq, false, 4);
    run_case(10103, 2, 2059, 602U, false, kHq, true, 8);
    run_case(9187, 2, 2047, 603U);
    run_case(9000, 6, 2048, 34U);  // a panel of 32 query rows, partly full and full
    run_case(9000, 8, 2048, 35U);
    run_case(3000, 2, 2048, 31U);   // the model's top_k, a column's keys over several blocks
    run_case(2500, 200, 2048, 41U); // a prefill-wide call: groups of columns, one block a column
    run_case(3000, 2, 2048, 51U, true); // --kv-dtype fp8: the build's one-byte row codes
    run_case(537, 11, 64, 119U, false, kHq, false, 8);
    // Two-page scoring walks on narrow and complete query panels.
    run_case(4401, 4, 511, 597U, false, kHq, false, 4);
    run_case(2053, 9, 511, 598U, false, kHq, true, 8);
    // Two full index panels and a tail across an eight-page scoring block.
    run_case(1025, 33, 257, 227U, false, kHq, false, 4);
    run_case(1025, 17, 257, 229U, false, kHq, false, 8);
    run_case(537, 9, 64, 111U, false, kHq, false, 2);
    run_case(537, 23, 64, 124U, false, kHq, false, 1);
    run_case(537, 7, 64, 110U, false, kHq, false, 3);
    // One query per sequence with an odd head count. The first call leaves fifteen
    // partial rows empty. The second crosses the last full 32-key tile.
    run_case(51, 1, 1, 181U, false, 11);
    run_case(535, 1, 513, 182U, true, 15);
    run_case(73, 1, 64, 61U, false, 1); // single-head fallback
    run_case(79, 3, 64, 62U, false, 3); // partial head tile
    run_case(57, 2, 17, 63U, true, 7);
    // Two rows straddle the warp-per-column threshold and leave a partial block.
    run_case(1023, 2, 64, 90U);
    run_case(1024, 2, 64, 91U);
    run_case(1025, 2, 64, 92U);
    // Compressed cache rows enter the MMA registers without a widened
    // shared plane. Exercise odd tails, both head layouts and both stores.
    run_case(1301, 3, 511, 296U, true, 16);
    run_case(1301, 3, 512, 297U, true, 12);
    run_case(1301, 7, 767, 298U, true, 13);
    run_case(1319, 192, 513, 299U, true, 16);
    // Two batches of keys straddle the warp threshold. Include
    // incomplete CTAs and both cache layouts.
    run_case(1027, 1, 71, 620U);
    run_case(3075, 2, 91, 621U, false, kHq, true);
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
    // Intermediate non-power-of-two split counts with populated and empty records.
    run_case(523, 31, 129, 652U, false, 16);
    run_case(421, 57, 13, 653U, true, 3);
    run_case(191, 95, 31, 654U, false, 7);
    // Two full BF16 gathers then a single-row tail on both softmax paths.
    run_case(397, 192, 65, 156U, false, 12);
    run_case(397, 192, 65, 157U, false, 13);
    // Split rows and a short final copy with a nonmultiple of 32 winners.
    run_case(2305, 3, 2047, 158U);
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
