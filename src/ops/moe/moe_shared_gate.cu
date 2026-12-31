// The one-row shared gate, folded in the order of the selected register-MMA schedule.
#include "core/device.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_select_internal.h"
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

// In an m16n8k16 operation the A row is the lane group, whereas B column
// t*Pack+r belongs to token t and independent K partition r. Keep only
// the product at row r and column t*Pack+r. Adjacent K partitions remain
// separate all the way to the same ascending FP32 sum as in single_row.
template <int Pack>
__global__ __launch_bounds__(32 * kWarps / Pack) void diagonal_row(generic::GemmArgs a) {
    static_assert(Pack == 2 || Pack == 4);
    constexpr int Tokens = 8 / Pack;
    const int warp       = threadIdx.x >> 5;
    const int group      = (threadIdx.x & 31) >> 2;
    const int quad       = threadIdx.x & 3;
    const int token      = group / Pack;
    const int rank       = group % Pack;
    const int steps      = a.k / kStep;
    const auto* x        = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float partial[kWarps][Tokens];

    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        const int base = warp * Pack + j * kWarps;
        if (base < steps) {
            const int pos    = (base + rank) * kStep + quad * Bf16Decoder::kRun;
            const bool valid = base + rank < steps;
            const uint4 w = (group < Pack && valid) ? Bf16Decoder::load(a, a.row_begin, pos).words
                                                    : make_uint4(0, 0, 0, 0);
            const uint4 v =
                (token < a.tokens && valid)
                    ? load_vec<uint4>(x + static_cast<std::int64_t>(token) * a.ldx + pos)
                    : make_uint4(0, 0, 0, 0);
            mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
            mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
        }
    }
    const int pair = 2 * quad;
    if ((group >> 1) == ((pair % Pack) >> 1)) {
        partial[warp * Pack + group][pair / Pack] = (group & 1) ? c1 : c0;
    }
    __syncthreads();
    const int col = threadIdx.x;
    if (col >= a.tokens) return;
    float sum = partial[0][col];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) sum += partial[i][col];
    store_output<Epilogue::Store>(a, 0, col, sum);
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
} // namespace

bool try_single_row_bf16(int schedule, const generic::GemmArgs& a, cudaStream_t stream) {
    if (a.rows != 1 || a.tokens < 1 || a.tokens > 32 || a.k < 2 * kWarps * kStep ||
        a.k > kTurns * kWarps * kStep || a.k % kStep || a.ldx % Bf16Decoder::kRun ||
        a.join_previous || a.release_next || !aligned_to(a.x, 16) || !aligned_to(a.codes, 16) ||
        !generic::current_features().mma_tensor)
        return false;
    const auto s = generic::rmma_schedule_info(schedule);
    if (s.warps_m != 1 || s.m_tiles != 1 || s.n_tiles != 1) return false;
#ifndef NINFERNO_WITHOUT_NVFP4
    if (s.warps_k == kRankWarps && s.cluster == kRanks && generic::current_features().clusters) {
        launch_cluster_gate(a, stream);
        return true;
    }
#endif
    if (s.warps_k != kWarps || s.cluster != 1) return false;
    if (a.tokens <= 4 && generic::current_features().mma_bf16_native &&
        !generic::current_features().clusters) {
        const bool pair   = a.tokens <= 2;
        const int threads = 32 * kWarps / (pair ? 4 : 2);
        CUDA_CHECK(pdl::launch({dim3(1), dim3(threads), 0, stream}, a.pdl_prefetch != 0, false,
                               pair ? diagonal_row<4> : diagonal_row<2>, a));
        return true;
    }
    const dim3 grid(1, (a.tokens + 7) / 8);
    CUDA_CHECK(pdl::launch({grid, dim3(32 * kWarps), 0, stream}, a.pdl_prefetch != 0, false,
                           single_row_kernel, a));
    return true;
}
} // namespace ninferno::ops::detail::moe
