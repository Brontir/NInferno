// The one-row shared gate, folded in the order of the selected BF16 schedule.
#include "core/device.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/moe/moe_shared_gate.h"

#include <array>

namespace ninferno::ops::detail::moe {

namespace {

using generic::Bf16Decoder;
using generic::Epilogue;
using generic::store_output;

constexpr int kWarps = 16;
constexpr int kStep  = 4 * Bf16Decoder::kRun;
constexpr int kTurns = 8;

// An unsplit BF16 K chain. The staged tile only contributes weight
// row zero. Broadcast its four aligned chunks instead of zero-filling
// and staging 63 inactive rows. One warp owns eight token columns.
__global__ __launch_bounds__(32) void single_row_staged_full(generic::GemmArgs a) {
    const int quad  = threadIdx.x % 4;
    const int token = blockIdx.x * 8 + threadIdx.x / 4;
    const auto* x   = static_cast<const __nv_bfloat16*>(a.x) +
                    static_cast<std::int64_t>(token < a.tokens ? token : 0) * a.ldx;
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(a.codes) +
                    static_cast<std::int64_t>(a.row_begin) * a.k;
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int step = 0; step < 2048; step += kStep) {
        const int col = step + quad * Bf16Decoder::kRun;
        const uint4 v = load_vec<uint4>(x + col);
        const uint4 r = load_vec<uint4>(w + col);
        mma_bf16(c0, c1, c2, c3, r.x, 0, r.y, 0, v.x, v.y);
        mma_bf16(c0, c1, c2, c3, r.z, 0, r.w, 0, v.z, v.w);
    }
    if (threadIdx.x >= 4) return;
    const int t = blockIdx.x * 8 + 2 * quad;
    if (t < a.tokens) store_output<Epilogue::Store>(a, 0, t, c0);
    if (t + 1 < a.tokens) store_output<Epilogue::Store>(a, 0, t + 1, c1);
}

// The first eight MMA rows use K split 2w, the last eight use 2w+1.
// Columns zero and one hold the corresponding weights. Only accumulator
// elements 0 and 3 of the first lane in each quad reach the output.
template <int Turns>
__global__ __launch_bounds__(32 * kWarps / 2) void paired_gate(generic::GemmArgs a) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, quad = lane % 4;
    const int start = blockIdx.y * 8;
    const int token = start + group;
    const auto* x   = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float2 partial[kWarps / 2][8];
    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int i = 0; i < (Turns > 0 ? Turns : kTurns); ++i) {
        const int base = (2 * warp + i * kWarps) * kStep;
        if constexpr (Turns == 0) {
            if (base >= a.k) break;
        }
        const int col = quad * Bf16Decoder::kRun;
        const auto* row =
            token < a.tokens ? x + static_cast<std::int64_t>(token) * a.ldx + base + col : nullptr;
        const auto lo = token < a.tokens ? load_vec<uint4>(row) : make_uint4(0, 0, 0, 0);
        const auto hi = token < a.tokens ? load_vec<uint4>(row + kStep) : make_uint4(0, 0, 0, 0);
        const auto w  = group < 2
                            ? Bf16Decoder::load(a, a.row_begin, base + group * kStep + col).words
                            : make_uint4(0, 0, 0, 0);
        mma_bf16(c0, c1, c2, c3, lo.x, hi.x, lo.y, hi.y, w.x, w.y);
        mma_bf16(c0, c1, c2, c3, lo.z, hi.z, lo.w, hi.w, w.z, w.w);
    }
    if (quad == 0) partial[warp][group] = make_float2(c0, c3);
    __syncthreads();
    if (threadIdx.x >= 8 || start + lane >= a.tokens) return;
    const float2 pair = partial[0][lane];
    float sum         = pair.x + pair.y;
#pragma unroll
    for (int i = 1; i < kWarps / 2; ++i) {
        const auto next = partial[i][lane];
        sum += next.x;
        sum += next.y;
    }
    store_output<Epilogue::Store>(a, 0, start + lane, sum);
}

void launch_paired(const generic::GemmArgs& a, cudaStream_t stream) {
    const dim3 grid(1, (a.tokens + 7) / 8);
    static_assert(kTurns == 8);
    auto kernel = paired_gate<0>;
    if (a.k % (kWarps * kStep) == 0) {
        constexpr int per = kStep * kWarps;
        static const auto full =
            std::array{paired_gate<2>, paired_gate<3>, paired_gate<4>, paired_gate<5>,
                       paired_gate<6>, paired_gate<7>, paired_gate<8>};
        kernel = full[a.k / per - 2];
    }
    CUDA_CHECK(pdl::launch({grid, dim3(32 * kWarps / 2), 0, stream}, a.pdl_prefetch != 0, false,
                           kernel, a));
}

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

constexpr int kRanks     = 8;
constexpr int kRankWarps = 8;
constexpr int kRankWidth = kRanks * kRankWarps * kStep;

#if NINFERNO_BUILD_ARCH >= 75
// Fit several K splits into one warp. A row is one split's weight,
// and Pitch columns are that split's activations. Of the cross-products,
// retain just the diagonal blocks. Keep both of the original reductions.
template <int Pitch, int Ranks, int Turns>
__global__ void diagonal_gate(generic::GemmArgs a) {
    constexpr int parallel = 8 / Pitch;
    constexpr int splits   = Ranks == 1 ? kWarps : kRankWarps;
    static_assert(splits % parallel == 0 && Ranks * Pitch <= 32);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, quad = lane % 4;
    const int weight     = warp * parallel + group;
    const int token      = group % Pitch;
    const int activation = warp * parallel + group / Pitch;
    const int steps      = a.k / kStep;
    const int rank       = warp / (splits / parallel);
    const int base       = steps * rank / Ranks - rank * splits;
    const int end        = steps * (rank + 1) / Ranks;
    const auto* x        = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float partial[Ranks * splits][Pitch];
    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#    pragma unroll
    for (int t = 0; t < Turns; ++t) {
#    if NINFERNO_SM75_MMA
        // The FP16 emulation converts every operand. Skip a wholly
        // empty turn with a uniform test before those conversions.
        if (base + warp * parallel + t * splits >= end) break;
#    endif
        const int sw = base + weight + t * splits, sx = base + activation + t * splits;
        const int col      = quad * Bf16Decoder::kRun;
        const bool present = group < parallel && sw < end;
        const uint4 w      = present ? Bf16Decoder::load(a, a.row_begin, sw * kStep + col).words
                                     : make_uint4(0, 0, 0, 0);
        const uint4 v =
            token < a.tokens && sx < end
                ? load_vec<uint4>(x + static_cast<std::int64_t>(token) * a.ldx + sx * kStep + col)
                : make_uint4(0, 0, 0, 0);
        // All lanes issue both instructions, even in an incomplete turn.
        // Never add a zero term to an inactive split's previous accumulator.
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
    if (warp) return;
    const int out = lane % Pitch;
    if constexpr (Ranks == 1) {
        if (lane >= a.tokens) return;
    }
    const int row = (lane / Pitch) % Ranks;
    float sum     = partial[row * splits][out];
#    pragma unroll
    for (int w = 1; w < splits; ++w) sum += partial[row * splits + w][out];
    const float mine = sum;
#    pragma unroll
    for (int r = 1; r < Ranks; ++r) sum += __shfl_sync(0xffffffffU, mine, r * Pitch + out);
    if (lane < a.tokens) store_output<Epilogue::Store>(a, 0, out, sum);
}

template <int Ranks, int Turns>
bool launch_diagonal(const generic::GemmArgs& a, cudaStream_t stream) {
    constexpr int splits = Ranks == 1 ? kWarps : kRankWarps;
    static_assert(Ranks * splits * 4 / 8 <= 32);
    const int pitch   = a.tokens == 1 ? 1 : a.tokens == 2 ? 2 : 4;
    const auto kernel = pitch == 1   ? diagonal_gate<1, Ranks, Turns>
                        : pitch == 2 ? diagonal_gate<2, Ranks, Turns>
                                     : diagonal_gate<4, Ranks, Turns>;
    const dim3 threads(32 * Ranks * splits * pitch / 8);
    CUDA_CHECK(pdl::launch({dim3(1), threads, 0, stream}, a.pdl_prefetch != 0, false, kernel, a));
    return true;
}
#endif

#ifndef NINFERNO_WITHOUT_NVFP4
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

bool try_single_row_staged(const generic::GemmArgs& a, cudaStream_t stream) {
    if (a.rows != 1 || a.k != 2048 || a.tokens < 1 || a.tokens > 8192 ||
        a.ldx % Bf16Decoder::kRun || !aligned_to(a.x, 16) || !aligned_to(a.codes, 16) ||
        a.join_previous || a.release_next || a.pdl_prefetch || generic::kernel_describe_target() ||
        !generic::current_features().mma_bf16_native)
        return false;
    single_row_staged_full<<<(a.tokens + 7) / 8, 32, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool try_single_row_bf16(int schedule, const generic::GemmArgs& a, cudaStream_t stream) {
    if (a.rows != 1 || a.tokens < 1 || a.tokens > 32 || a.k < 2 * kWarps * kStep ||
        a.k > kTurns * kWarps * kStep || a.k % kStep || a.ldx % Bf16Decoder::kRun ||
        a.join_previous || a.release_next || !aligned_to(a.x, 16) || !aligned_to(a.codes, 16) ||
        !generic::current_features().mma_tensor)
        return false;
    const auto s = generic::rmma_schedule_info(schedule);
    if (s.warps_m != 1 || s.m_tiles != 1 || s.n_tiles != 1) return false;
    // Two complete K steps feed the paired form of the one-CTA schedule.
    if (s.warps_k == kWarps && s.cluster == 1 && a.tokens > 4 && a.k % (2 * kStep) == 0 &&
        generic::current_features().mma_bf16_native) {
        launch_paired(a, stream);
        return true;
    }
#ifndef NINFERNO_WITHOUT_NVFP4
    if (s.warps_k == kRankWarps && s.cluster == kRanks && generic::current_features().clusters) {
        if (a.tokens <= 4) {
            if (a.k <= kRankWidth) return launch_diagonal<kRanks, 1>(a, stream);
            return launch_diagonal<kRanks, 2>(a, stream);
        }
        launch_cluster_gate(a, stream);
        return true;
    }
#endif
    if (s.warps_k != kWarps || s.cluster != 1) return false;
#if NINFERNO_BUILD_ARCH >= 75
    if (a.tokens <= 4) return launch_diagonal<1, kTurns>(a, stream);
#endif
    const dim3 grid(1, (a.tokens + 7) / 8);
    CUDA_CHECK(pdl::launch({grid, dim3(32 * kWarps), 0, stream}, a.pdl_prefetch != 0, false,
                           single_row_kernel, a));
    return true;
}
} // namespace ninferno::ops::detail::moe
