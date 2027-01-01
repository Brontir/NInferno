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

// Permute every slot and leave four active pairs in the final block. A
// cancellation in the first column distinguishes rank from physical order.
void check_single_combine(DeviceContext& device, int tokens, int k) {
    constexpr int hidden = 520;
    const int n          = tokens * k;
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

void check_select(DeviceContext& device, int experts, int k, bool sigmoid) {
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
    a.expert_scale   = static_cast<float*>(g.p);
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
            const float expected = score[e] / sum * a.routed_scale * scale[e];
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
    const auto run = [&](bool fused) {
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
        if (fused && projected) {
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
}

void check_plan(DeviceContext& device, int experts, int tokens) {
    constexpr int k = 8, width = 7;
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
    DeviceBuffer output((2 * n + 3 * jobs + 1) * sizeof(int));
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
    moe::launch_plan(p, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    if (from_device<int>(p.slot_of, n) != slots || from_device<int>(p.packed_token, n) != packed ||
        from_device<int>(p.job_expert, jobs) != job_expert ||
        from_device<int>(p.job_begin, jobs) != job_begin ||
        from_device<int>(p.job_count, jobs) != job_count ||
        from_device<int>(p.job_total, 1)[0] != total) {
        throw std::runtime_error("incorrect MoE job or stable slot map");
    }
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) return 77;
        DeviceContext device;
        for (int k = 8; k <= 17; ++k) {
            check_single_combine(device, 1, k);
            check_single_combine(device, 2, k);
        }
        for (int e : {255, 256, 257, 512, 513, 640}) {
            check_plan(device, e, 19);
            check_plan(device, e, 8193);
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
