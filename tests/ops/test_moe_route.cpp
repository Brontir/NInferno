// Device routing primitives against an independent host selection and ordering oracle.
#include "core/device.h"
#include "ops/moe/moe_internal.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace moe = ninferno::ops::detail::moe;

namespace {

// All jobs of one dominant expert straddle several 64-way tile
// boundaries. The remaining experts have short and incomplete jobs.
void check_compact_boundaries(DeviceContext& device, int tokens, int width) {
    constexpr int k = 8, experts = 256;
    const int n        = tokens * k;
    const int capacity = moe::max_jobs(n, experts, width);
    std::vector<int> ids(n);
    std::vector<std::vector<int>> by_id(experts);
    for (int i = 0; i < n; ++i) {
        const int id = i % k == 0 ? 255 : (i * 13 + i / k) % 249;
        ids[i]       = id;
        by_id[id].push_back(i);
    }
    auto input            = to_device(ids);
    constexpr int tickets = 513;
    const int words       = 2 * n + 3 * capacity + 1 + tickets;
    DeviceBuffer data(words * sizeof(int));
    data.fill(0xff);
    moe::PlanArgs a;
    a.ids          = static_cast<int*>(input.p);
    a.experts      = experts;
    a.assignments  = n;
    a.top_k        = k;
    a.job_columns  = width;
    a.slot_of      = static_cast<int*>(data.p);
    a.packed_token = a.slot_of + n;
    a.job_expert   = a.packed_token + n;
    a.job_begin    = a.job_expert + capacity;
    a.job_count    = a.job_begin + capacity;
    a.job_total    = a.job_count + capacity;
    a.zero_tickets = a.job_total + 1;
    a.zero_count   = tickets;
    moe::launch_plan(a, device.stream);
    device.synchronize();
    std::vector<int> expected(words, -1);
    int slot = 0, jobs = 0;
    for (int e = 0; e < experts; ++e) {
        int begin = slot;
        for (int i : by_id[e]) {
            expected[i]          = slot;
            expected[n + slot++] = i / k;
        }
        for (int b = begin; b < slot; b += width) {
            expected[2 * n + jobs]                = e;
            expected[2 * n + capacity + jobs]     = b;
            expected[2 * n + 2 * capacity + jobs] = std::min(width, slot - b);
            ++jobs;
        }
    }
    expected[2 * n + 3 * capacity] = jobs;
    std::fill_n(expected.end() - tickets, tickets, 0);
    if (from_device<int>(data, words) != expected)
        throw std::runtime_error("incorrect compact expert offsets or jobs");
}

// All products and partial sums below are exact in FP32.
void check_router_packets(DeviceContext& device) {
    if (!build_features().mma_bf16_native) return;
    constexpr int E = 48, K = 2048, T = 17, ld = K + 8;
    std::vector<std::uint16_t> x(T * ld, f32_to_bf16(1000.f)), w(E * K);
    std::vector<float> bias(E), expected(E * T + 4, 7000.f);
    auto dy = to_device(expected);
    for (int e = 0; e < E; e++) {
        bias[e] = e / 4.f;
        for (int p = 0; p < K; p++) w[e * K + p] = f32_to_bf16(float((e + 7 * p) % 13 - 6));
    }
    for (int t = 0; t < T; t++) {
        for (int p = 0; p < K; p++) x[t * ld + p] = f32_to_bf16(float((t + 11 * p) % 19 - 9));
        for (int e = 0; e < E; e++) {
            float y = bias[e];
            for (int p = 0; p < K; p++)
                y += float(((t + 11 * p) % 19 - 9) * ((e + 7 * p) % 13 - 6));
            expected[t * E + e] = y;
        }
    }
    auto dx = to_device(x), dw = to_device(w), db = to_device(bias);
    moe::GemmArgs a{};
    a.w.codes = static_cast<const std::uint8_t*>(dw.p);
    a.w.k     = K;
    a.x       = dx.p;
    a.ldx     = ld;
    a.rows    = E;
    a.tokens  = T;
    a.bias    = db.p;
    a.out_f32 = static_cast<float*>(dy.p);
    // Three 64-row CTAs are exactly half a six-SM grid.
    if (!moe::launch_router_staged(a, 6, device.stream))
        throw std::runtime_error("full BF16 router packets declined");
    cuda_synchronize(device.stream);
    if (from_device<float>(dy, expected.size()) != expected)
        throw std::runtime_error("incorrect BF16 router logits or guard");
}
// Make every active block's scale exactly one. The last lane alone sets
// the maximum, so a lane-local scale or a missing reduction is visible.
void check_short_pack(DeviceContext& device, int k, int stride, int rows, bool mx) {
    const int ld    = moe::moe_w4a8_ld(k);
    const int tasks = rows * ld / 32;
    std::vector<std::uint16_t> x(rows * stride, f32_to_bf16(8192.0F));
    std::vector<std::int8_t> codes(rows * ld + 16, 77);
    std::vector<float> scales(tasks + 4, 17.0F), sums(tasks + 4, 19.0F);
    auto dc = to_device(codes), ds = to_device(scales), dm = to_device(sums);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < ld; c += 32) {
            const int b       = (r * ld + c) / 32;
            const bool active = c < k && b % 3 != 1;
            scales[b]         = active ? 1.0F : 0.0F;
            if (!mx) sums[b] = 0.0F;
            for (int j = 0; j < 32; ++j) {
                const int v = !active ? 0 : j == 31 ? (mx ? 448 : 127) : (j + r) % 3 ? 1 : -1;
                if (c < k) x[r * stride + c + j] = f32_to_bf16(static_cast<float>(v));
                const int bits        = v == 0 ? 0 : v == 448 ? 0x7e : v < 0 ? 0xb8 : 0x38;
                codes[r * ld + c + j] = static_cast<std::int8_t>(mx ? bits : v);
                if (!mx) sums[b] += static_cast<float>(v);
            }
        }
    }
    auto dx = to_device(x);
    const moe::MoeW4a8Buffers out{static_cast<std::int8_t*>(dc.p), static_cast<float*>(ds.p),
                                  static_cast<float*>(dm.p), ld};
    const auto pack = mx ? moe::launch_moe_mx8_quantize : moe::launch_moe_w4a8_quantize;
    pack(dx.p, stride, k, rows, out, device.stream);
    cuda_synchronize(device.stream);
    if (from_device<std::int8_t>(dc, codes.size()) != codes ||
        from_device<float>(ds, scales.size()) != scales ||
        from_device<float>(dm, sums.size()) != sums)
        throw std::runtime_error("short group pack changed codes, scales, sums or a guard");
}

// Permute every slot with full and partial strips. A
// cancellation in the first column distinguishes rank from physical order.
void check_strip_combine(DeviceContext& device, int tokens, int k, int hidden) {
    const int n = tokens * k;
    std::vector<std::uint16_t> y(n * hidden), shared(tokens * hidden),
        seed(shared.size() + 16, 0x4141);
    std::vector<int> slots(n);
    std::vector<float> weights(n);
    for (int rank = 0; rank < n; ++rank) {
        const int slot    = n - rank - 1;
        slots[rank]       = slot;
        weights[rank]     = rank % k < 3 ? 1.0F : (rank + 1) / 37.0F;
        const float first = rank % k == 0   ? 1.0e9F
                            : rank % k == 1 ? -1.0e9F
                            : rank % k == 2 ? 1.0F
                                            : 0.0F;
        y[slot * hidden]  = f32_to_bf16(first);
        for (int h = 1; h < hidden; ++h) {
            y[slot * hidden + h] = f32_to_bf16(((13 * slot + h) % 29 - 14) * 0.25F);
        }
    }
    for (int i = 0; i < tokens * hidden; ++i) {
        seed[8 + i] = f32_to_bf16((i % 7 - 3) * 0.25F);
        shared[i]   = f32_to_bf16((i % 11 - 5) * 0.125F);
    }
    auto dy = to_device(y), ds = to_device(slots), dw = to_device(weights);
    auto dx = to_device(shared), dg = to_device_bf16(std::vector<float>(tokens, 0.0F));
    for (int mode : {0, 1, 3, 4, 5, 7}) {
        auto expected = seed;
        for (int i = 0; i < tokens * hidden; ++i) {
            float sum = 0.0F;
            for (int r = 0; r < k; ++r) {
                const int rank = (i / hidden) * k + r;
                const auto v   = y[slots[rank] * hidden + i % hidden];
                sum            = std::fma(weights[rank], bf16_to_f32(v), sum);
            }
            if (mode & 1) sum = std::fma(mode & 2 ? 0.5F : 1.0F, bf16_to_f32(shared[i]), sum);
            if (mode & 4) sum += bf16_to_f32(seed[i + 8]);
            expected[i + 8] = f32_to_bf16(sum);
        }
        auto out = to_device(seed);
        moe::CombineArgs args;
        args.y            = dy.p;
        args.slot_of      = static_cast<int*>(ds.p);
        args.weights      = static_cast<float*>(dw.p);
        args.shared       = mode & 1 ? dx.p : nullptr;
        args.shared_gate  = mode & 2 ? dg.p : nullptr;
        args.add_residual = (mode >> 2) & 1;
        args.out          = static_cast<std::uint16_t*>(out.p) + 8;
        args.hidden       = hidden;
        args.top_k        = k;
        args.tokens       = tokens;
        moe::launch_combine(args, device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        if (from_device<std::uint16_t>(out, seed.size()) != expected) {
            throw std::runtime_error("incorrect ordered MoE combine");
        }
    }
}

void check_select(DeviceContext& device, int experts, int k, bool sigmoid, bool scaled = true) {
    constexpr int tokens = 17;
    std::vector<float> logits(tokens * experts), bias(experts), scale(experts);
    for (int e = 0; e < experts; ++e) {
        bias[e]  = e % 13 == 0 ? std::numeric_limits<float>::quiet_NaN() : 0.125F * (e % 3);
        scale[e] = 1.0F + (e % 7) * 0.25F;
        for (int t = 0; t < tokens; ++t) {
            // All tied, winners in one lane, then mixed and partially filled lanes.
            logits[t * experts + e] = t == 0   ? 0.0F
                                      : t == 1 ? (e % 32 == 1 ? 2.0F : -2.0F)
                                               : 0.25F * ((e * 17 + 3 * t) % 29 - 14);
        }
    }
    auto x = to_device(logits), b = to_device(bias), g = to_device(scale);
    DeviceBuffer ids(tokens * k * sizeof(int)), weights(tokens * k * sizeof(float));
    moe::SelectArgs a;
    a.logits         = static_cast<float*>(x.p);
    a.experts        = experts;
    a.top_k          = k;
    a.tokens         = tokens;
    a.sigmoid        = sigmoid;
    a.routed_scale   = 1.25F;
    a.selection_bias = sigmoid ? static_cast<float*>(b.p) : nullptr;
    a.expert_scale   = scaled ? static_cast<float*>(g.p) : nullptr;
    a.ids            = static_cast<int*>(ids.p);
    a.weights        = static_cast<float*>(weights.p);
    moe::launch_select(a, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    const auto selected = from_device<int>(ids, tokens * k);
    const auto result   = from_device<float>(weights, tokens * k);
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> score(experts), rank(experts);
        for (int e = 0; e < experts; ++e) {
            const float l = logits[t * experts + e];
            score[e]      = sigmoid ? 1.0F / (1.0F + std::exp(-l)) : std::exp(l);
            rank[e]       = sigmoid ? score[e] + bias[e] : score[e];
            if (std::isnan(rank[e])) rank[e] = -std::numeric_limits<float>::infinity();
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](int i, int j) { return rank[i] > rank[j]; });
        float sum = 0.0F;
        for (int i = 0; i < k; ++i) sum += score[order[i]];
        for (int i = 0; i < k; ++i) {
            const int e          = order[i];
            const float expected = score[e] / sum * a.routed_scale * (scaled ? scale[e] : 1.0F);
            if (selected[t * k + i] != e || !(std::abs(result[t * k + i] - expected) < 1e-5F))
                throw std::runtime_error("incorrect MoE pick or weight");
        }
    }
}

// Compare every word of the fused route with separate selection and planning.
// Guard the output vectors, unused jobs, ticket clear and the 128-assignment boundary.
void check_fused(DeviceContext& device, int experts, int tokens, int k, bool sigmoid,
                 bool projected = false) {
    const int n           = tokens * k;
    const int width       = 3;
    const int jobs        = moe::max_jobs(n, experts, width);
    constexpr int tickets = 513;
    const int words       = 2 + 4 * n + 3 * jobs + 1 + tickets;
    std::vector<float> logits(tokens * experts), bias(experts), scale(experts);
    for (int e = 0; e < experts; ++e) {
        bias[e]  = e % 5 == 0 ? -1.0F : 0.125F * (e % 3);
        scale[e] = 1.0F + (e % 7) * 0.25F;
        for (int t = 0; t < tokens; ++t) {
            // Equal, many winners in one lane, the last id, then too few scores in the window.
            logits[t * experts + e] = t % 4 == 0   ? 0.0F
                                      : t % 4 == 1 ? (e % 32 == 1 ? 2.0F : -2.0F)
                                      : t % 4 == 2 ? (e == experts - 1 ? 0.000001F : 0.0F)
                                                   : (e < k - 1 ? 40.0F : -40.0F);
        }
    }
    if (projected) round_to_bf16(logits);
    auto bf = to_device_bf16(logits);
    auto x = to_device(logits), b = to_device(bias), g = to_device(scale);
    DeviceBuffer output(words * sizeof(int));
    const auto run = [&](bool fused, bool pack = false) {
        CUDA_CHECK(cudaMemsetAsync(output.p, 0xa5, output.bytes, device.stream));
        auto* ids = static_cast<int*>(output.p) + 1;
        moe::SelectArgs a;
        a.logits         = static_cast<float*>(x.p);
        a.experts        = experts;
        a.top_k          = k;
        a.tokens         = tokens;
        a.sigmoid        = sigmoid;
        a.renormalize    = !sigmoid;
        a.routed_scale   = 1.25F;
        a.selection_bias = sigmoid ? static_cast<float*>(b.p) : nullptr;
        a.expert_scale   = sigmoid ? static_cast<float*>(g.p) : nullptr;
        a.ids            = ids;
        a.weights        = reinterpret_cast<float*>(ids + n);
        moe::PlanArgs p;
        p.ids          = ids;
        p.assignments  = n;
        p.top_k        = k;
        p.experts      = experts;
        p.job_columns  = width;
        p.packed_token = ids + 2 * n;
        p.slot_of      = p.packed_token + n;
        p.job_expert   = p.slot_of + n;
        p.job_begin    = p.job_expert + jobs;
        p.job_count    = p.job_begin + jobs;
        p.job_total    = p.job_count + jobs;
        p.zero_tickets = p.job_total + 1;
        p.zero_count   = tickets;
        if (fused && projected && pack) {
            // All live blocks quantize to 127 with scale one. The final
            // block can contain padding and the final row can straddle CTAs.
            constexpr int live = 736, ld = 768;
            const auto tasks = tokens * ld / 32;
            std::vector<std::uint16_t> h(tokens * live, f32_to_bf16(127.0F));
            DeviceBuffer input(h.size() * 2), codes(tokens * ld), planes(2 * tasks * sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(input.p, h.data(), input.bytes, cudaMemcpyHostToDevice,
                                       device.stream));
            moe::GemmArgs q{};
            q.x      = bf.p;
            q.xq     = input.p;
            q.xq_ldx = q.xq_k = live;
            q.xq_ld           = ld;
            q.xq_lanes        = 8;
            q.xq_group        = 1;
            q.xq_codes        = static_cast<std::int8_t*>(codes.p);
            q.xq_scales       = static_cast<float*>(planes.p);
            q.xq_sums         = q.xq_scales + tasks;
            const bool hit    = moe::try_packed_plan(a, p, q, device.stream, false);
            if (hit != (sigmoid && experts > 256 && experts <= 512 && n <= 128)) {
                throw std::runtime_error("incorrect R8 route eligibility");
            }
            if (!hit) {
                moe::launch_select_plan(a, p, device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
            } else {
                std::vector<float> stats(2 * tasks);
                std::vector<std::int8_t> bytes(tokens * ld);
                CUDA_CHECK(cudaMemcpyAsync(stats.data(), planes.p, planes.bytes,
                                           cudaMemcpyDeviceToHost, device.stream));
                CUDA_CHECK(cudaMemcpyAsync(bytes.data(), codes.p, codes.bytes,
                                           cudaMemcpyDeviceToHost, device.stream));
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                for (int j = 0; j < tasks; ++j) {
                    const int v = (j % (ld / 32) < live / 32) ? 127 : 0;
                    if (stats[j] != (v ? 1.f : 0.f) || stats[tasks + j] != 32 * v ||
                        !std::all_of(bytes.begin() + 32 * j, bytes.begin() + 32 * (j + 1),
                                     [v](int b) { return b == v; }))
                        throw std::runtime_error("incorrect R8 activation");
                }
            }
        } else if (fused && projected) {
            const bool hit = moe::try_projected_plan(a, p, bf.p, device.stream, false);
            if (hit != (sigmoid && experts > 256 && experts <= 512 && n <= 128)) {
                throw std::runtime_error("incorrect projected route eligibility");
            }
            if (!hit) moe::launch_select_plan(a, p, device.stream);
        } else if (fused) {
            moe::launch_select_plan(a, p, device.stream);
        } else {
            moe::launch_select(a, device.stream);
            moe::launch_plan(p, device.stream);
        }
        std::vector<int> result(words);
        CUDA_CHECK(cudaMemcpyAsync(result.data(), output.p, output.bytes, cudaMemcpyDeviceToHost,
                                   device.stream));
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        return result;
    };
    const auto reference = run(false);
    if (run(true) != reference) { throw std::runtime_error("incorrect fused MoE route"); }
    if (projected && run(true, true) != reference) {
        throw std::runtime_error("incorrect fused R8 plan");
    }
}

void check_plan(DeviceContext& device, int experts, int tokens, int width = 7) {
    constexpr int k = 8;
    const int n    = tokens * k;
    const int jobs = moe::max_jobs(n, experts, width);
    std::vector<std::vector<int>> by_expert(experts);
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) {
        // Concentrate half of the assignments, with tail experts and partial jobs.
        const int t = i / k;
        const int e = ((t % 2 == 0 ? 0 : t * 13) + i % k) % experts;
        ids[i]      = e;
        by_expert[e].push_back(i);
    }
    std::vector<int> slots(n), packed(n), job_expert(jobs, -1), job_begin(jobs, -1),
        job_count(jobs, -1);
    int slot = 0, total = 0;
    for (int e = 0; e < experts; ++e) {
        const auto& orders = by_expert[e];
        const int size     = static_cast<int>(orders.size());
        for (int j = 0; j < size; j += width) {
            job_expert[total]  = e;
            job_begin[total]   = slot + j;
            job_count[total++] = std::min(width, size - j);
        }
        for (const int x : orders) {
            slots[x]       = slot;
            packed[slot++] = x / k;
        }
    }
    auto input = to_device(ids);
    constexpr int tickets = 97;
    DeviceBuffer output((2 * n + 3 * jobs + 1 + tickets) * sizeof(int));
    output.fill(0xff);
    moe::PlanArgs p;
    p.ids          = static_cast<int*>(input.p);
    p.assignments  = n;
    p.top_k        = k;
    p.experts      = experts;
    p.job_columns  = width;
    p.slot_of      = static_cast<int*>(output.p);
    p.packed_token = p.slot_of + n;
    p.job_expert   = p.packed_token + n;
    p.job_begin    = p.job_expert + jobs;
    p.job_count    = p.job_begin + jobs;
    p.job_total    = p.job_count + jobs;
    p.zero_tickets = p.job_total + 1;
    p.zero_count   = tickets;
    moe::launch_plan(p, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    if (from_device<int>(p.slot_of, n) != slots || from_device<int>(p.packed_token, n) != packed ||
        from_device<int>(p.job_expert, jobs) != job_expert ||
        from_device<int>(p.job_begin, jobs) != job_begin ||
        from_device<int>(p.job_count, jobs) != job_count ||
        from_device<int>(p.job_total, 1)[0] != total ||
        from_device<int>(p.zero_tickets, tickets) != std::vector<int>(tickets, 0)) {
        throw std::runtime_error("incorrect MoE job or stable slot map");
    }
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) return 77;
        DeviceContext device;
        check_router_packets(device);
        check_compact_boundaries(device, 4097, 8);
        check_compact_boundaries(device, 8192, 16);
        check_compact_boundaries(device, 8193, 32);
        check_compact_boundaries(device, 16383, 64);
        for (bool mx : {false, true}) {
            check_short_pack(device, 512, 512, 3, mx);
            check_short_pack(device, 704, 728, 5, mx);
            check_short_pack(device, 128, 128, 1, mx);
            check_short_pack(device, 2048, 2048, 65, mx);
        }
        // A 1536-feature row uses three wide CTAs per token.
        // T=32 sits exactly at the paired cutoff.
        for (int k : {8, 10, 16, 17}) {
            for (int t : {32, 33, 64}) check_strip_combine(device, t, k, 1536);
        }
        for (int k = 8; k <= 17; ++k) {
            for (int t : {1, 2, 3, 4, 5}) {
                check_strip_combine(device, t, k, 520);
                check_strip_combine(device, t, k, 576);
                const int edge = (32768 / k / 64) * 64;
                check_strip_combine(device, t, k, edge);
                check_strip_combine(device, t, k, edge + 64);
            }
        }
        // A lane per assignment or expert, including one over capacity.
        for (int e : {127, 128, 129, 255, 256, 257, 511, 512, 513}) {
            for (int t : {15, 16, 17, 31, 32, 33, 63, 64, 65}) check_plan(device, e, t);
        }
        // A whole stripe, an uneven split, both sides of
        // the size switch and the unsupported-width fallback.
        check_plan(device, 128, 16384, 8);
        check_plan(device, 256, 32767, 16);
        check_plan(device, 257, 32768, 32);
        check_plan(device, 512, 32769, 64);
        check_plan(device, 511, 65535, 8);
        check_plan(device, 512, 16385);
        // Cross the first window, the wider CTA and the next round at top-8.
        for (int e : {128, 256, 257, 512}) {
            for (int t : {255, 256, 257, 1023, 1024, 1025, 2049}) check_plan(device, e, t);
        }
        for (int e : {255, 256, 257, 512, 513, 640}) {
            check_plan(device, e, 19);
            check_plan(device, e, 8193);
            // The assignment window owns at most 64 blocks of
            // 512 lanes. Probe its last block and the fallback.
            for (int t : {4095, 4096, 4097}) check_plan(device, e, t);
        }
        for (int e : {257, 383, 511, 512, 513}) {
            for (int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16}) {
                check_fused(device, e, t, 10, false);
                check_fused(device, e, t, 10, true);
                check_fused(device, e, t, 10, true, true);
            }
            check_fused(device, e, 4, 32, false);
            check_fused(device, e, 16, 8, true);
            check_fused(device, e, 16, 8, true, true);
            check_fused(device, e, 1, 10, false, true);
        }
        // A standalone prompt with full and partial expert rows, no optional inputs.
        for (int e : {127, 128, 129, 255, 256, 257}) check_select(device, e, 8, false, false);
        for (int e : {32, 64, 65, 128, 129, 256, 257, 384, 512, 513, 1024}) {
            for (int k : {1, 2, 8, 32}) {
                check_select(device, e, k, false);
                check_select(device, e, k, true);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "MoE route: " << e.what() << '\n';
        return 1;
    }
}
