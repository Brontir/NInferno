// DSA Ops (ninferno/ops/dsa.h, #1608) against FP64 references on the host: the indexer keys
// (LayerNorm with bias), each column's key set (a valid top-k: size, increasing order, and no
// unselected key scoring above a selected one beyond rounding; every key while the column sees
// at most top_k), and multi-query attention over the set. Slot storage, two batch rows.
#include "core/arena.h"
#include "core/device.h"
#include "ninferno/ops/dsa.h"
#include "ops/op_tester.h"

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

constexpr int kIx = 128, kD = 256, kHq = 16, kHix = 4;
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

// One case: B rows of `keys` positions each; W query columns a row at the last W positions.
void run_case(int keys, int width, int top_k, std::uint32_t seed) {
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
    const auto q  = randoms(std::size_t(kIx) * kHix * t, seed + 3, -1.0F, 1.0F);
    const auto hw = randoms(std::size_t(kHix) * t, seed + 4, -1.0F, 1.0F);
    std::vector<int> pos(t);
    for (int c = 0; c < t; ++c) pos[c] = keys - width + c % width;
    DeviceBuffer d_q = to_device_bf16(q), d_hw = to_device_bf16(hw), d_pos = to_device_i32(pos);
    DeviceBuffer d_idx(std::size_t(top_k) * t * 4), d_cnt(std::size_t(t) * 4);
    Tensor idx(d_idx.p, DType::I32, {top_k, t}), cnt(d_cnt.p, DType::I32, {t});
    const float scale = 1.0F / std::sqrt(float(kIx)) / std::sqrt(float(kHix));
    DeviceArena arena(ops::dsa_select_workspace_bytes(keys, t) + (1 << 20));
    ops::dsa_select(Tensor(d_q.p, DType::BF16, {kIx, kHix, t}),
                    Tensor(d_hw.p, DType::BF16, {kHix, t}), scale, Tensor(d_pos.p, DType::I32, {t}),
                    kBatch, cache, top_k, keys, arena, idx, cnt, nullptr);
    cuda_synchronize();
    const auto sel    = from_device_i32(d_idx, std::size_t(top_k) * t);
    const auto counts = from_device_i32(d_cnt, t);
    for (int c = 0; c < t; ++c) {
        const int b = c / width, n = pos[c] + 1;
        std::vector<double> score(n);
        double big = 0;
        for (int s = 0; s < n; ++s) {
            double sum = 0;
            for (int h = 0; h < kHix; ++h) {
                double dot = 0;
                for (int d = 0; d < kIx; ++d) {
                    dot += double(q[(std::size_t(c) * kHix + h) * kIx + d]) *
                           keys_got[(std::size_t(b) * capacity + s) * kIx + d];
                }
                sum += scale * hw[std::size_t(c) * kHix + h] * std::max(dot, 0.0);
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
    const auto kv_k  = randoms(std::size_t(kD) * capacity * kBatch, seed + 5, -1.0F, 1.0F);
    const auto kv_v  = randoms(std::size_t(kD) * capacity * kBatch, seed + 6, -1.0F, 1.0F);
    const auto qa    = randoms(std::size_t(kD) * kHq * t, seed + 7, -1.0F, 1.0F);
    DeviceBuffer d_k = to_device_bf16(kv_k), d_v = to_device_bf16(kv_v), d_qa = to_device_bf16(qa);
    DeviceBuffer d_out(std::size_t(kD) * kHq * t * 2);
    ops::Gemma4KvLayer kv;
    kv.k    = Tensor(d_k.p, DType::BF16, {kD, capacity, 1, kBatch});
    kv.v    = Tensor(d_v.p, DType::BF16, {kD, capacity, 1, kBatch});
    kv.rows = Tensor(d_rows.p, DType::I32, {kBatch});
    Tensor out(d_out.p, DType::BF16, {kD, kHq, t});
    const float attn_scale = 0.0625F;
    DeviceArena attn_arena(ops::dsa_sparse_attention_workspace_bytes(t, kHq) + (1 << 20));
    ops::dsa_sparse_attention(Tensor(d_qa.p, DType::BF16, {kD, kHq, t}), kv, kBatch, idx, cnt,
                              attn_scale, attn_arena, out, nullptr);
    cuda_synchronize();
    const auto got = from_device_bf16(d_out, std::size_t(kD) * kHq * t);
    for (int c = 0; c < t; ++c) {
        const int b = c / width;
        for (int h = 0; h < kHq; ++h) {
            std::vector<double> logit(counts[c]);
            double mx = -INFINITY;
            for (int i = 0; i < counts[c]; ++i) {
                const int s = sel[std::size_t(c) * top_k + i];
                double dot  = 0;
                for (int d = 0; d < kD; ++d) {
                    dot += double(qa[(std::size_t(c) * kHq + h) * kD + d]) *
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
                const double g = got[(std::size_t(c) * kHq + h) * kD + d];
                check(std::abs(g - y) <= 1e-2 + 1e-2 * std::abs(y), "attention", c, d);
            }
        }
    }
    std::printf("dsa keys %d width %d top_k %d: %s\n", keys, width, top_k,
                failures == 0 ? "ok" : "FAILED");
}

} // namespace

int main() {
    if (cuda_unavailable()) return 0;
    run_case(40, 3, 64, 11U);       // every column sees at most top_k keys: all of them
    run_case(700, 3, 64, 21U);      // top 64 of 698..700
    run_case(3000, 2, 2048, 31U);   // the model's top_k, a column's keys over several blocks
    run_case(2500, 200, 2048, 41U); // a prefill-wide call: groups of columns, one block a column
    if (failures != 0) {
        std::printf("dsa: %d failures\n", failures);
        return 1;
    }
    std::cout << "dsa: all checks passed\n";
    return 0;
}
