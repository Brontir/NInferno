// Routing kernels of the generic MoE Op: top-k selection, the expert-major slot plan with its job
// list, and the weighted combine. Every one is deterministic: the selection breaks exact ties
// toward the lower expert id, the plan orders an expert's slots by assignment (token-major, then
// rank), and the combine adds a token's experts in rank order.
#include "ops/moe/moe_route.cuh"
#include "ops/moe/moe_route_short.cuh"

#include "core/per_device.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/arch_limits.h"
#include "ops/moe/moe_internal.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops::detail::moe {
namespace {

constexpr int kSelectWarps    = 8;
// Warps that plan a short call: one assignment a lane, 16 tokens of top-8.
constexpr int kPlanShortWarps = 4;
// A combine CTA covers 64 runs of eight features of one token: a token of 2048..2816 features
// spreads over four to six CTAs instead of one.
constexpr int kCombineThreads = 64;
// Experts whose runs a thread has in flight before it sums them.
constexpr int kCombineBatch = 8;

template <int PerLane>
__global__ __launch_bounds__(kSelectWarps * 32) void select_kernel(SelectArgs a) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int token = static_cast<int>(blockIdx.x) * kSelectWarps + (static_cast<int>(threadIdx.x) >> 5);
    if (token >= a.tokens) return;
    select_token_lanes<PerLane, true>(a, token, lane);
}

// Four independent rows per block. A full lane removes the expert
// bounds in the standalone selector and eight picks unroll the winner
// loop. Keep the existing ranks, sorting network and all reductions.
constexpr int kEightWarps = 4;

template <int PerLane, bool Plain>
__global__ __launch_bounds__(kEightWarps * 32) void select_eight_kernel(SelectArgs a) {
    const int token = static_cast<int>(blockIdx.x) * kEightWarps + (threadIdx.x >> 5);
    if (token >= a.tokens) return;
    a.experts = 32 * PerLane;
    a.top_k   = 8;
    if constexpr (Plain) {
        a.sigmoid        = 0;
        a.selection_bias = nullptr;
        a.expert_scale   = nullptr;
    }
    select_token_lanes<PerLane, true>(a, token, threadIdx.x & 31);
}

template <int PerLane, int Mode>
__global__ __launch_bounds__(128) void select_staged(SelectArgs a) {
    const int token = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (token >= a.tokens) return;
    __shared__ unsigned scratch[4][PerLane * 32];
    auto* row           = scratch[threadIdx.x / 32];
    const float* logits = a.logits + static_cast<std::int64_t>(token) * a.experts;
    const float NegInf  = -CUDART_INF_F;
    float l[PerLane], bias[PerLane];
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        const int e   = lane + 32 * i;
        const bool in = e < a.experts;
        l[i]          = in ? logits[e] : NegInf;
        bias[i]       = in && a.selection_bias != nullptr ? a.selection_bias[e] : 0.0F;
    }
    float m = NegInf;
    if (!a.sigmoid) {
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            if (lane + 32 * i < a.experts) m = fmaxf(m, l[i]);
        }
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, o));
    }
    float score[PerLane];
    unsigned key[PerLane];
    float z = 0.0F;
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        const int e = lane + 32 * i;
        score[i]    = 0.0F;
        key[i]      = 0U;
        if (e < a.experts) {
            score[i] = a.sigmoid ? 1.0F / (1.0F + expf(-l[i])) : expf(l[i] - m);
            z += a.sigmoid ? 0.0F : score[i];
            const float r = score[i] + bias[i];
            key[i]        = rank_key(r != r ? NegInf : r);
        }
    }
    if (!a.sigmoid) {
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffU, z, o);
    }


    bool picked = false;
    int id      = 0;
    if constexpr (PerLane == 16 && Mode == 1) {
        if (!a.sigmoid)
            picked = try_wide_picks(key, a.top_k, lane, row, id);
        else
            picked = pick_wide_window(key, a.top_k, lane, id);
    }
#pragma unroll
    for (int i = 0; i < PerLane; ++i) row[lane + 32 * i] = __float_as_uint(score[i]);
    __syncwarp();
    if (!picked)
        for (int slot = 0; slot < a.top_k; ++slot) {
            unsigned largest[4] = {};
#pragma unroll
            for (int i = 0; i < PerLane; ++i) largest[i % 4] = max(largest[i % 4], key[i]);
            const unsigned high =
                warp_max(max(max(largest[0], largest[1]), max(largest[2], largest[3])));
            unsigned local = 0;
#pragma unroll
            for (int i = 0; i < PerLane; ++i)
                if (key[i] == high) local |= 1U << i;
            const unsigned mine = local ? ~unsigned(lane + 32 * (__ffs(local) - 1)) : 0U;
            const int chosen    = static_cast<int>(~warp_max(mine));
#pragma unroll
            for (int i = 0; i < PerLane; ++i)
                if (i * 32 + lane == chosen) key[i] = 0;
            if (lane == slot) id = chosen;
        }
    const float scale = a.expert_scale ? a.expert_scale[id] : 1.f;
    float mine        = __uint_as_float(row[id]);
    if (!a.sigmoid) mine /= z;
    float sum = 0;
    if (a.renormalize)
        for (int i = 0; i < a.top_k; ++i) sum += __shfl_sync(0xffffffffU, mine, i);
    if (lane < a.top_k) {
        float w = a.renormalize ? mine / sum : mine;
        w *= a.routed_scale;
        if (a.expert_scale) w *= scale;
        const auto j = static_cast<std::int64_t>(token) * a.top_k + lane;
        a.ids[j]     = id;
        a.weights[j] = w;
    }
}

}
void launch_select(const SelectArgs& args, cudaStream_t stream) {
    if (args.tokens > kPlanWarps && args.top_k == 8 &&
        (args.experts == 128 || args.experts == 256)) {
        const unsigned blocks =
            static_cast<unsigned>((args.tokens + kEightWarps - 1) / kEightWarps);
        const bool plain = !args.sigmoid && !args.selection_bias && !args.expert_scale;
        const auto kernel =
            args.experts == 128
                ? (plain ? select_eight_kernel<4, true> : select_eight_kernel<4, false>)
                : (plain ? select_eight_kernel<8, true> : select_eight_kernel<8, false>);
        kernel<<<blocks, kEightWarps * 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const unsigned blocks = static_cast<unsigned>((args.tokens + kSelectWarps - 1) / kSelectWarps);
    const auto kernel     = args.experts <= 64    ? select_kernel<2>
                            : args.experts <= 128 ? select_kernel<4>
                            : args.experts <= 256 ? select_kernel<8>
                            : args.experts <= 512 ? select_kernel<16>
                                                  : select_kernel<kPerLane>;
    kernel<<<blocks, kSelectWarps * 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}


}
