// The one-row shared gate, folded in the order of the selected register-MMA schedule.
#include "core/device.h"
#include "ops/generic/generic_gemm.cuh"
#include <cooperative_groups.h>
#include "ops/moe/moe_shared_gate.h"

namespace ninferno::ops::detail::moe {

namespace {

using generic::Bf16Decoder;
using generic::Epilogue;
using generic::store_output;

constexpr int kWarps = 16;
constexpr int kStep  = 4 * Bf16Decoder::kRun;
constexpr int kTurns = 8;

// A warp computes a 16-by-8 fragment. Only its first quad has any live output.
// Keep all B lanes (one quad per token), but share only the first row of A's
// accumulator. This eliminates 15/16 of the partial tile and its reloads.
__global__ __launch_bounds__(kWarps * 32) void single_row_kernel(generic::GemmArgs a) {
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int quad   = lane & 3;
    const int group  = lane >> 2;
    const int start  = blockIdx.y * 8;
    const int tokens = a.tokens - start;
    const int steps  = a.k / kStep;
    const auto* x    = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float2 partial[kWarps][4];

    pdl::wait_for_dependencies();
    if (a.pdl_prefetch != 0 && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        const int step = warp + j * kWarps;
        if (step < steps) {
            const int at = step * kStep + quad * Bf16Decoder::kRun;
            const uint4 w =
                group == 0 ? Bf16Decoder::load(a, a.row_begin, at).words : make_uint4(0, 0, 0, 0);
            const uint4 v =
                group < tokens
                    ? load_vec<uint4>(x + static_cast<std::int64_t>(start + group) * a.ldx + at)
                    : make_uint4(0, 0, 0, 0);
            mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
            mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
        }
    }
    if (group == 0) partial[warp][quad] = make_float2(c0, c1);
    __syncthreads();
    if (threadIdx.x >= 4) return;

    // Preserve the ascending warp sum, including partially populated last rounds.
    float2 sum = partial[0][quad];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
        const float2 pair = partial[w][quad];
        sum.x += pair.x;
        sum.y += pair.y;
    }
    if (quad * 2 < tokens) store_output<Epilogue::Store>(a, 0, start + quad * 2, sum.x);
    if (quad * 2 + 1 < tokens) store_output<Epilogue::Store>(a, 0, start + quad * 2 + 1, sum.y);
}

#ifndef NINFERNO_WITHOUT_NVFP4
constexpr int kRanks     = 8;
constexpr int kRankWarps = 8;
constexpr int kRankWidth = kRanks * kRankWarps * kStep;

// A rank produces one row of eight scalars. The first warp of rank zero
// pulls all eight rows concurrently, one quad per source rank. The two
// ordered folds are the schedule's original warp and cluster sums.
template <int Turns>
__global__ __launch_bounds__(32 * kRankWarps) void single_row_dsm_kernel(generic::GemmArgs a) {
    const auto cluster = cooperative_groups::this_cluster();
    const int rank     = blockIdx.z;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int quad     = lane & 3;
    const int group    = lane >> 2;
    const int start    = blockIdx.y * 8;
    const int tokens   = a.tokens - start;
    const int steps    = a.k / kStep;
    const auto* x      = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float2 partial[kRankWarps][4];
    __shared__ float2 result[4];
    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#    pragma unroll
    for (int i = 0; i < Turns; ++i) {
        const int step = steps * rank / kRanks + warp + i * kRankWarps;
        if (step < steps * (rank + 1) / kRanks) {
            const int at = step * kStep + quad * Bf16Decoder::kRun;
            const uint4 w =
                group == 0 ? Bf16Decoder::load(a, a.row_begin, at).words : make_uint4(0, 0, 0, 0);
            const uint4 v =
                group < tokens
                    ? load_vec<uint4>(x + static_cast<std::int64_t>(start + group) * a.ldx + at)
                    : make_uint4(0, 0, 0, 0);
            mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
            mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
        }
    }
    if (group == 0) partial[warp][quad] = make_float2(c0, c1);
    __syncthreads();
    float2 sum{};
    if (threadIdx.x < 4) {
        sum = partial[0][quad];
#    pragma unroll
        for (int i = 1; i < kRankWarps; ++i) {
            const auto v = partial[i][quad];
            sum.x += v.x;
            sum.y += v.y;
        }
        result[quad] = sum;
    }
    cluster.sync();
    if (!rank && !warp) sum = (*cluster.map_shared_rank(&result, group))[quad];
    // No rank may release its shared memory while rank zero still reads it.
    cluster.sync();
    if (rank || warp) return;
    const float2 mine = sum;
#    pragma unroll
    for (int r = 1; r < kRanks; ++r) {
        sum.x += __shfl_sync(0xffffffffU, mine.x, r * 4 + quad);
        sum.y += __shfl_sync(0xffffffffU, mine.y, r * 4 + quad);
    }
    if (group) return;
    if (quad * 2 < tokens) store_output<Epilogue::Store>(a, 0, start + quad * 2, sum.x);
    if (quad * 2 + 1 < tokens) store_output<Epilogue::Store>(a, 0, start + quad * 2 + 1, sum.y);
}

void launch_cluster_gate(const generic::GemmArgs& a, cudaStream_t stream) {
    static_assert(kTurns * kWarps * kStep == 2 * kRankWidth);
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = kRanks;
    attrs[1].id               = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim  = dim3(1, (a.tokens + 7) / 8, kRanks);
    cfg.blockDim = dim3(32 * kRankWarps);
    cfg.stream   = stream;
    cfg.attrs    = attrs;
    cfg.numAttrs = a.pdl_prefetch && pdl::supported() ? 2 : 1;
    auto kernel  = a.k <= kRankWidth ? single_row_dsm_kernel<1> : single_row_dsm_kernel<2>;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, a));
}
#endif
// An MMA column group and its matching A row are an independent split.
// Only the diagonal blocks contribute to the output.
template <int Pitch>
__global__ void diagonal_gate(generic::GemmArgs a) {
    constexpr int parallel = 8 / Pitch;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, quad = lane % 4;
    const int weight     = warp * parallel + group;
    const int token      = group % Pitch;
    const int activation = warp * parallel + group / Pitch;
    const int steps      = a.k / kStep;
    const auto* x        = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float partial[kWarps][Pitch];
    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int t = 0; t < kTurns; ++t) {
        const int sw = weight + t * kWarps, sx = activation + t * kWarps;
        const int col      = quad * Bf16Decoder::kRun;
        const bool present = group < parallel && sw < steps;
        const uint4 w      = present ? Bf16Decoder::load(a, a.row_begin, sw * kStep + col).words
                                     : make_uint4(0, 0, 0, 0);
        const uint4 v =
            token < a.tokens && sx < steps
                ? load_vec<uint4>(x + static_cast<std::int64_t>(token) * a.ldx + sx * kStep + col)
                : make_uint4(0, 0, 0, 0);
        const float prev0 = c0, prev1 = c1;
        mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
        mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
        if (!present) {
            c0 = prev0;
            c1 = prev1;
        }
    }
    const int first = quad * 2 - group * Pitch;
    if (first >= 0 && first < Pitch) partial[weight][first] = c0;
    if (first + 1 >= 0 && first + 1 < Pitch) partial[weight][first + 1] = c1;
    __syncthreads();
    const int out = threadIdx.x;
    if (out >= a.tokens) return;
    float sum = partial[0][out];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) sum += partial[w][out];
    store_output<Epilogue::Store>(a, 0, out, sum);
}

#ifndef NINFERNO_WITHOUT_NVFP4
// Each warp performs several logical warps of the cluster schedule.
// The first 32 threads each fold one pair of results within its rank.
template <int Warps, int Turns>
__global__ __launch_bounds__(Warps * 32) void local_gate(generic::GemmArgs a) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, quad = lane % 4;
    const int steps = a.k / kStep;
    const auto* x   = static_cast<const __nv_bfloat16*>(a.x);
    const int start = blockIdx.y * 8, tokens = a.tokens - start;
    __shared__ float2 data[kRanks][kRankWarps][4];
    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
#    pragma unroll
    for (int q = 0; q < kRanks * kRankWarps / Warps; ++q) {
        const int id   = warp + q * Warps;
        const int rank = id / kRankWarps, index = id % kRankWarps;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#    pragma unroll
        for (int t = 0; t < Turns; ++t) {
            const int step = steps * rank / kRanks + index + t * kRankWarps;
            if (step < steps * (rank + 1) / kRanks) {
                const int at  = step * kStep + quad * Bf16Decoder::kRun;
                const uint4 w = group == 0 ? Bf16Decoder::load(a, a.row_begin, at).words
                                           : make_uint4(0, 0, 0, 0);
                const uint4 v =
                    group < tokens
                        ? load_vec<uint4>(x + static_cast<std::int64_t>(start + group) * a.ldx + at)
                        : make_uint4(0, 0, 0, 0);
                mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
                mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
            }
        }
        if (group == 0) data[rank][index][quad] = make_float2(c0, c1);
    }
    __syncthreads();
    if (warp) return;
    float2 sum = data[group][0][quad];
#    pragma unroll
    for (int i = 1; i < kRankWarps; ++i) {
        auto v = data[group][i][quad];
        sum.x += v.x;
        sum.y += v.y;
    }
    const float2 mine = sum;
#    pragma unroll
    for (int i = 1; i < kRanks; ++i) {
        sum.x += __shfl_sync(0xffffffffU, mine.x, i * 4 + quad);
        sum.y += __shfl_sync(0xffffffffU, mine.y, i * 4 + quad);
    }
    if (group) return;
    if (2 * quad < tokens) store_output<Epilogue::Store>(a, 0, start + quad * 2, sum.x);
    if (2 * quad + 1 < tokens) store_output<Epilogue::Store>(a, 0, start + quad * 2 + 1, sum.y);
}
#endif

} }
