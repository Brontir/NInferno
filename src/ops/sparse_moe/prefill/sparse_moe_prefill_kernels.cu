#include "core/weight.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"
#include "ops/sparse_moe/prefill/sparse_moe_q8_warp.cuh"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_geometry.h"
#include "ops/linear/common/epilogue.cuh"
// The NVFP4 expert-bank kernels below issue kind::mxf4nvf4 (Blackwell-only); the Ada build
// keeps this TU for its K/IQ-quant expert routes and refuses NVFP4 banks at the wrapper.
#ifndef NINFERNO_WITHOUT_NVFP4
#    include "ops/linear/nvfp4/nvfp4_a4_mma.cuh"
#    include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#    include "ops/linear/nvfp4/nvfp4_geometry.h"
#    include "ops/linear/nvfp4/nvfp4_layout.h"
#endif
#include "ops/linear/q4/q4_rowsplit_storage.cuh"
#include "ops/linear/q5/q5_rowsplit_storage.cuh"
#include "ops/linear/q6/q6_rowsplit_storage.cuh"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"
#include "ops/sparse_moe/sparse_moe_route.cuh"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"
#include "ninferno/ops/prefill_routes.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {

constexpr int kHidden       = 2048;
constexpr int kExperts      = 256;
constexpr int kRouterRows   = 257;
constexpr int kTopK         = 8;
constexpr int kIntermediate = 512;

constexpr int kRouterBM      = 16;
constexpr int kRouterBN      = 64;
constexpr int kRouterBK      = 64;
constexpr int kRouterStages  = 2;
constexpr int kRouterWarps   = 8;
constexpr int kRouterThreads = 32 * kRouterWarps;

constexpr int kRouterSimtThreads   = 256;
constexpr int kRouterSimtMaxTokens = 16;

// Two rows share the input conversion, four or six columns share each
// weight load. Adjacent x blocks read the same two rows. The leading
// blocks of y encode the activation independently in the same launch.
template <int Tile>
__global__ __launch_bounds__(
    kRouterSimtThreads,
    (Tile == 4
         ? 6
         : 4)) void sparse_moe_prefill_router_simt_kernel(const __nv_bfloat16* __restrict__ x,
                                                          const __nv_bfloat16* __restrict__ weight,
                                                          float* __restrict__ scores, int tokens,
                                                          std::
                                                              uint8_t* __restrict__ quantized_codes,
                                                          std::
                                                              uint8_t* __restrict__ quantized_scales,
                                                          float input_scale_divisor) {
    constexpr int Rows   = 2;
    constexpr int groups = kHidden / 16;
    constexpr int extra  = Tile * groups / kRouterSimtThreads;
    static_assert((Tile == 4 || Tile == 6) && kHidden == 8 * kRouterSimtThreads);
    const int block = static_cast<int>(blockIdx.y) - extra;
    const int tid   = static_cast<int>(threadIdx.x);
    const int first = static_cast<int>(blockIdx.x) * Tile;
    if (block < 0) {
        const int task = first * groups + (block + extra) * kRouterSimtThreads + tid;
        if (quantized_codes && task < tokens * groups) {
            const auto v = quantize_nvfp4_k16(x + task * 16, input_scale_divisor);
            store_vec(quantized_codes + task * 8, make_uint2(v.codes_lo, v.codes_hi));
            quantized_scales[task] = v.scale;
        }
        return;
    }
    const auto get4 = [&](const __nv_bfloat16* src, int i) {
        return load_vec<uint4>(src + i * kHidden + tid * 8);
    };
    const auto cv = [](uint4 v, int j) {
        const std::uint32_t xb[4]{v.x, v.y, v.z, v.w};
        return bf16x2_bits_to_float2(xb[j]);
    };
    // Pad the shared gate and any short final tile with valid rows.
    // Only the original coordinates write scores.
    uint4 w[Rows], input[Tile];
#pragma unroll
    for (int r = 0; r < Rows; r++) w[r] = get4(weight, min(block * Rows + r, kRouterRows - 1));
#pragma unroll
    for (int t = 0; t < Tile; t++) input[t] = get4(x, min(first + t, tokens - 1));
    float acc[Rows][Tile]{};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float2 a[Rows];
#pragma unroll
        for (int r = 0; r < Rows; r++) a[r] = cv(w[r], j);
#pragma unroll
        for (int t = 0; t < Tile; t++) {
            const float2 b = cv(input[t], j);
#pragma unroll
            for (int r = 0; r < Rows; r++) {
                acc[r][t] = fmaf(a[r].x, b.x, acc[r][t]);
                acc[r][t] = fmaf(a[r].y, b.y, acc[r][t]);
            }
        }
    }
    // Only lane zero publishes. Its descending shuffle tree and the
    // serial addition of eight warp totals keep the original FP32 order.
    __shared__ float2 partial[kRouterSimtThreads / 32][Rows][Tile / 2];
#pragma unroll
    for (int r = 0; r < Rows; r++) {
#pragma unroll
        for (int t = 0; t < Tile; t++) {
            float v = acc[r][t];
#pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(kFullWarpMask, v, d);
            acc[r][t] = v;
        }
    }
    if ((tid & 31) == 0) {
#pragma unroll
        for (int r = 0; r < Rows; r++) {
#pragma unroll
            for (int t = 0; t < Tile; t += 2)
                partial[tid / 32][r][t / 2] = make_float2(acc[r][t], acc[r][t + 1]);
        }
    }
    __syncthreads();
    const int r = tid % Rows, t = tid / Rows;
    const int row = block * Rows + r, token = first + t;
    if (t < Tile && row < kRouterRows && token < tokens) {
        float total = 0;
#pragma unroll
        for (int i = 0; i < kRouterSimtThreads / 32; i++) {
            const float2 pair = partial[i][r][t / 2];
            total += (t & 1) ? pair.y : pair.x;
        }
        scores[token * kSparseMoeRouterScoreRows + row] = total;
    }
}

// Use the deeper stage when every block can run on a distinct SM. For a
// single wave, trade column reuse for a deeper K stage and fewer handoffs.
constexpr int kRouterNarrow = 32;
constexpr int kRouterBlocks = (kRouterRows + kRouterBM - 1) / kRouterBM;
// A call with work for half the board takes more rows a tile: each tile reads its tokens' whole
// activation, so three of them read a sixth of what seventeen do.
constexpr int kRouterWideBM     = 96;
constexpr int kRouterWideBlocks = (kRouterRows + kRouterWideBM - 1) / kRouterWideBM;

constexpr bool wide_router(int tokens, int sms) {
    return 2 * kRouterWideBlocks * ((tokens + kRouterBN - 1) / kRouterBN) >= sms;
}

constexpr bool narrow_router(int tokens, int sms) {
    const int columns = (tokens + kRouterNarrow - 1) / kRouterNarrow;
    return kRouterBlocks * columns <= sms;
}

// Use one warp for each 16-expert by eight-token tile while
// all tiles fit a single wave and one original token block.
constexpr bool packet_grid(int tokens, int sms) {
    return NINFERNO_BUILD_ARCH >= 80 && tokens <= kRouterNarrow &&
           kRouterBlocks * ((tokens + 7) / 8) <= sms;
}

// Private ring of 16 expert rows and eight tokens. Issue three
// sector-aligned copies a lane. The low two bits rotate each
// eight-value sector within the row for the subsequent LDMATRIX.
__global__ __launch_bounds__(32) void packet_router(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                                    float* y, int tokens) {
    constexpr int Depth = 8;
    constexpr int steps = kHidden / 32;
    const int lane = threadIdx.x, group = lane / 4, p = lane % 4;
    const int row = blockIdx.x * 16, tok = blockIdx.y * 8;
    __shared__ __align__(16) __nv_bfloat16 tile[Depth][24][32];
    const auto copy = [&](int i) {
        const int offset = 32 * i + 8 * p;
        const int sector = 8 * (p ^ (group / 2));
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = min(row + 8 * h + group, kRouterRows - 1);
            cp_async<16, Cache::cg>(&tile[i % Depth][8 * h + group][sector],
                                    w + r * kHidden + offset);
        }
        const int t = min(tok + group, tokens - 1);
        cp_async<16, Cache::cg>(&tile[i % Depth][16 + group][sector], x + t * kHidden + offset);
    };
#pragma unroll
    for (int i = 0; i < Depth - 1; i++) {
        copy(i);
        cp_commit();
    }
    float c[4]  = {};
    const int r = lane % 16, l = lane % 8;
#pragma unroll 8
    for (int i = 0; i < steps; i++) {
        if (i + Depth - 1 < steps) copy(i + Depth - 1);
        cp_commit();
        cp_wait<Depth - 1>();
        __syncwarp();
        auto& current = tile[i % Depth];
        unsigned b[4];
        ldmatrix_x4(b[0], b[1], b[2], b[3],
                    smem_addr(&current[16 + l][8 * ((lane / 8) ^ (l / 2))]));
#pragma unroll
        for (int j = 0; j < 2; j++) {
            unsigned a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3],
                        smem_addr(&current[r][8 * ((j * 2 + lane / 16) ^ (l / 2))]));
            mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[2 * j], b[2 * j + 1]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int e = row + 8 * (i / 2) + group, t = tok + 2 * p + (i & 1);
        if (t < tokens && e < kRouterRows) y[t * kSparseMoeRouterScoreRows + e] = c[i];
    }
}

template <int BM, int BN, int StageK>
__global__ __launch_bounds__(BN * 4, 2) void sparse_moe_prefill_router_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ scores, int tokens) {
    // The short native tile fits two 24 KiB stages. Without async copies retain
    // the smaller stage so a thread does not stage twelve packets through registers.
    constexpr int BK = StageK == 256 && !NINFERNO_HAS_CP_ASYNC ? 128 : StageK;
    static_assert(BK != 256 || BN == 32);
    static_assert(BM % 16 == 0 && BN % 8 == 0 && BK % 64 == 0 && kHidden % BK == 0);
    // Each warp produces eight tokens, preserving the original K16 MMA chain.
    __shared__ __align__(16) __nv_bfloat16 Ws[kRouterStages][BM * BK];
    __shared__ __align__(16) __nv_bfloat16 Xs[kRouterStages][BN * BK];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int row0   = static_cast<int>(blockIdx.x) * BM;
    const int token0 = static_cast<int>(blockIdx.y) * BN;

    constexpr int kTiles = BM / 16;
    float acc[kTiles][4]{};

    auto stage_inputs = [&](int stage, int kt) {
        const int k0 = kt * BK;
        for (int item = tid; item < BM * (BK / 8); item += BN * 4) {
            const int row   = item / (BK / 8);
            const int k8    = item - row * (BK / 8);
            const int rr    = row0 + row;
            auto* dst       = &Ws[stage][row * BK + gemm_swz64(row, k8 * 8)];
            const auto* src = weight +
                              static_cast<std::int64_t>(rr < kRouterRows ? rr : 0) * kHidden + k0 +
                              k8 * 8;
            cp_async_zfill<16, Cache::cg>(dst, src, rr < kRouterRows ? 16 : 0);
        }
        for (int item = tid; item < BN * (BK / 8); item += BN * 4) {
            const int col = item / (BK / 8);
            const int k8  = item - col * (BK / 8);
            const int tt  = token0 + col;
            auto* dst     = &Xs[stage][col * BK + gemm_swz64(col, k8 * 8)];
            const auto* src =
                x + static_cast<std::int64_t>(tt < tokens ? tt : 0) * kHidden + k0 + k8 * 8;
            cp_async_zfill<16, Cache::cg>(dst, src, tt < tokens ? 16 : 0);
        }
    };

#pragma unroll
    for (int stage = 0; stage < kRouterStages; ++stage) {
        stage_inputs(stage, stage);
        cp_commit();
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    constexpr int kUnroll = BK == 256 ? 2 : 1;
#pragma unroll kUnroll
    for (int kt = 0; kt < kHidden / BK; ++kt) {
        const int stage = kt & 1;
        cp_wait<kRouterStages - 1>();
        __syncthreads();

        if constexpr (BK == 256) {
            // A single x4 activation load serves two adjacent K16 products.
            // Retain the second half of the slab across the refill so the
            // next copies overlap eight dependent MMAs in their original order.
            struct Pair {
                unsigned weights[2][kTiles][4];
                unsigned values[4];
            };

            auto gather = [&](int slot, Pair& p) {
                const int brow = warp * 8 + b_rin;
                const int bcol = slot * 32 + (lane >> 3) * 8;
                auto& v        = p.values;
                ldmatrix_x4(v[0], v[1], v[2], v[3],
                            smem_addr(&Xs[stage][brow * BK + gemm_swz64(brow, bcol)]));
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = slot * 32 + j * 16 + a_coloff;
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) {
                        const int row = n * 16 + a_rowoff;
                        auto& w       = p.weights[j][n];
                        ldmatrix_x4(w[0], w[1], w[2], w[3],
                                    smem_addr(&Ws[stage][row * BK + gemm_swz64(row, col)]));
                    }
                }
            };
            auto accumulate = [&](const Pair& p) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) {
                        const auto& w = p.weights[j][n];
                        mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], w[0], w[1], w[2], w[3],
                                 p.values[2 * j], p.values[2 * j + 1]);
                    }
                }
            };
            constexpr int kHalf = BK / 64;
#pragma unroll
            for (int i = 0; i < kHalf; ++i) {
                Pair p;
                gather(i, p);
                accumulate(p);
            }
            Pair tail[kHalf];
#pragma unroll
            for (int i = 0; i < kHalf; ++i) gather(i + kHalf, tail[i]);
            __syncthreads();
            const int next = kt + kRouterStages;
            if (next < kHidden / BK) { stage_inputs(stage, next); }
            cp_commit();
#pragma unroll
            for (int i = 0; i < kHalf; ++i) accumulate(tail[i]);
        } else {
#pragma unroll
            for (int ki = 0; ki < BK / 16; ++ki) {
                unsigned af[4];
                unsigned bf[2];
                const int acol = ki * 16 + a_coloff;
                const int brow = warp * 8 + b_rin;
                const int bcol = ki * 16 + b_koff;
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(&Xs[stage][brow * BK + gemm_swz64(brow, bcol)]));
#pragma unroll
                for (int n = 0; n < kTiles; ++n) {
                    const int arow = n * 16 + a_rowoff;
                    ldmatrix_x4(af[0], af[1], af[2], af[3],
                                smem_addr(&Ws[stage][arow * BK + gemm_swz64(arow, acol)]));
                    mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3],
                             bf[0], bf[1]);
                }
            }
            __syncthreads();
            const int next = kt + kRouterStages;
            if (next < kHidden / BK) { stage_inputs(stage, next); }
            cp_commit();
        }
    }
    cp_wait<0>();

    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int c   = token0 + warp * 8 + 2 * lid;
#pragma unroll
    for (int n = 0; n < kTiles; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = row0 + n * 16 + gid + (i >> 1) * 8, token = c + (i & 1);
            if (row < kRouterRows && token < tokens)
                scores[static_cast<std::int64_t>(token) * kSparseMoeRouterScoreRows + row] =
                    acc[n][i];
        }
}

__global__ void sparse_moe_prefill_select_count_kernel(const float* __restrict__ scores,
                                                       int* __restrict__ ids,
                                                       float* __restrict__ alpha,
                                                       float* __restrict__ shared_scale,
                                                       int* __restrict__ local_rank,
                                                       int* __restrict__ tile_counts, int tokens) {
    __shared__ int counts[kExperts];
    __shared__ float selected_logits[kSparseMoeRouteTileTokens][kTopK];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < kExperts) { counts[tid] = 0; }
    __syncthreads();

    const int token = static_cast<int>(blockIdx.x) * kSparseMoeRouteTileTokens + warp;
    if (token < tokens) {
        const int selected = sparse_moe_select_prefill(scores + static_cast<std::int64_t>(token) *
                                                                    kSparseMoeRouterScoreRows,
                                                       ids + token * kTopK, alpha + token * kTopK,
                                                       shared_scale + token, selected_logits[warp]);
        if (lane < kTopK) { local_rank[token * kTopK + lane] = atomicAdd(&counts[selected], 1); }
    }
    __syncthreads();
    if (tid < kExperts) {
        tile_counts[static_cast<std::int64_t>(blockIdx.x) * kExperts + tid] = counts[tid];
    }
}

// Inclusive counts end each column with its expert's total.
// Adjacent threads handle neighboring experts and 32 independent
// segments cover the full tile history. Transpose the segment
// totals for a warp scan without requiring another global pass.
constexpr int kRouteColumns = 8;

template <int Rows>
__global__ __launch_bounds__(kRouteColumns *
                             32) void sparse_tile_totals(const int* __restrict__ counts,
                                                         int* __restrict__ inclusive, int tiles) {
    static_assert(kExperts % kRouteColumns == 0);
    __shared__ int boundary[32][kRouteColumns + 1];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int seg = tid / kRouteColumns, column = tid % kRouteColumns;
    const int e     = blockIdx.x * kRouteColumns + column;
    const int first = seg * Rows;
    int packet[Rows];
#pragma unroll
    for (int r = 0; r < Rows; r++)
        packet[r] = first + r < tiles ? counts[(first + r) * kExperts + e] : 0;
#pragma unroll
    for (int r = 1; r < Rows; r++) packet[r] += packet[r - 1];
    boundary[seg][column] = packet[Rows - 1];
    __syncthreads();
    const int own = boundary[lane][warp];
    int sum       = own;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int x = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += x;
    }
    __syncwarp();
    boundary[lane][warp] = sum - own;
    __syncthreads();
    const int origin = boundary[seg][column];
#pragma unroll
    for (int r = 0; r < Rows; r++)
        if (first + r < tiles) inclusive[(first + r) * kExperts + e] = origin + packet[r];
}

// Each CTA needs just the final row to locate all its experts.
// One emits the job list. A map entry adds its expert's offset
// to the count through the previous tile and its local rank.
constexpr int kMapItems = 2;

__global__ __launch_bounds__(kExperts) void sparse_tile_index(
    const int* __restrict__ ids, const int* __restrict__ local_rank,
    const int* __restrict__ inclusive, int tiles, int assignments, int job_bn,
    int* __restrict__ offsets, int* __restrict__ experts, int* __restrict__ columns,
    int* __restrict__ job_count, int* __restrict__ inverse, int* __restrict__ packed) {
    constexpr int stride = 32;
    static_assert(kExperts == 256 && kTopK == 8 && kSparseMoeRouteTileTokens == 8);
    __shared__ int starts[kExperts], totals[8];
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    const int n    = inclusive[(tiles - 1) * kExperts + e];
    const int jobs = job_bn == 64 ? (n + 63) / 64 : (n + 31) / 32;
    // At most 32768 assignments and at most one tail job per expert.
    static_assert(kSparseMoePrefillSliceMax == 4096);
    const int both = n + (jobs << 16);
    int prefix     = both;
#pragma unroll
    for (int d = 1; d < stride; d *= 2) {
        int prev = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += prev;
    }
    if (lane == 31) totals[warp] = prefix;
    const int live = __syncthreads_count(n != 0);
    prefix -= both;
#pragma unroll
    for (int w = 0; w < 7; ++w)
        if (w < warp) prefix += totals[w];
    const int start = prefix & 0xffff, job = prefix >> 16;
    starts[e] = start;
    __syncthreads();
    if (!blockIdx.x) {
        offsets[e] = start;
        if (e == kExperts - 1) {
            offsets[kExperts] = start + n;
            job_count[0]      = job + jobs;
            job_count[1]      = live;
        }
        for (int i = 0; i < jobs; ++i) {
            experts[job + i] = e;
            columns[job + i] = i * job_bn;
        }
    }
#pragma unroll
    for (int i = 0; i < kMapItems; ++i) {
        const int j = (blockIdx.x * kMapItems + i) * kExperts + e;
        if (j >= assignments) break;
        const int id = ids[j], t = j / kTopK, tile = t / kSparseMoeRouteTileTokens;
        const int at =
            starts[id] + (tile ? inclusive[(tile - 1) * kExperts + id] : 0) + local_rank[j];
        inverse[j] = at;
        packed[at] = t;
    }
}

// Partition each expert's history into Segments contiguous ranges. Each
// segment has a full expert row, so loads from adjacent threads are contiguous.
template <int Segments>
__global__ __launch_bounds__(Segments* kExperts) void sparse_moe_prefill_scan_kernel(
    const int* __restrict__ tile_counts, int* __restrict__ tile_bases,
    int* __restrict__ expert_offsets, int* __restrict__ route_job_experts,
    int* __restrict__ route_job_columns, int* __restrict__ route_job_count, int route_tiles,
    int job_bn, int tokens, bool adaptive) {
    static_assert(kExperts == 256 && Segments * kExperts <= 1024);
    constexpr int warps = kExperts / 32;
    __shared__ int prefix[Segments][kExperts];
    __shared__ int slots[warps], work[warps];
    const int tid     = static_cast<int>(threadIdx.x);
    const int segment = tid / kExperts;
    const int expert  = tid % kExperts;
    const int lane    = tid & 31;
    const int warp    = tid >> 5;
    const int span    = (route_tiles + Segments - 1) / Segments;
    const int lo      = span * segment;
    const int hi      = min(lo + span, route_tiles);
    int own           = 0;
    for (int t = lo; t < hi; ++t) own += tile_counts[t * kExperts + expert];
    if constexpr (Segments > 1) {
        prefix[segment][expert] = own;
        __syncthreads();
    }
    int count = 0, jobs = 0, start = 0, job = 0;
    if (segment == 0) {
        if constexpr (Segments > 1) {
#pragma unroll
            for (int i = 0; i < Segments; ++i) count += prefix[i][expert];
        } else
            count = own;
        jobs  = (count + job_bn - 1) / job_bn;
        start = count;
        job   = jobs;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int a = __shfl_up_sync(0xffffffffU, start, d);
            const int b = __shfl_up_sync(0xffffffffU, job, d);
            if (lane >= d) {
                start += a;
                job += b;
            }
        }
        if (lane == 31) {
            slots[warp] = start;
            work[warp]  = job;
        }
    }
    const int touched = __syncthreads_count(count > 0);
    if (segment == 0) {
        int x = lane < warp ? slots[lane] : 0;
        int y = lane < warp ? work[lane] : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        x = __reduce_add_sync(0xffffffffU, x);
        y = __reduce_add_sync(0xffffffffU, y);
#else
#    pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            x += __shfl_xor_sync(0xffffffffU, x, d);
            y += __shfl_xor_sync(0xffffffffU, y, d);
        }
#endif
        start += x - count;
        job += y - jobs;
        expert_offsets[expert] = start;
        if (expert == kExperts - 1) {
            const int total          = job + jobs;
            expert_offsets[kExperts] = start + count;
            route_job_count[0]       = adaptive && total * 2 > 7 * tokens ? -total : total;
            route_job_count[1]       = touched;
        }
        if constexpr (Segments > 1) {
            int cursor = start;
#pragma unroll
            for (int i = 0; i < Segments; ++i) {
                const int n       = prefix[i][expert];
                prefix[i][expert] = cursor;
                cursor += n;
            }
        }
    }
    if constexpr (Segments > 1) {
        __syncthreads();
        start = prefix[segment][expert];
    }
    for (int t = lo; t < hi; ++t) {
        const int at   = t * kExperts + expert;
        tile_bases[at] = start;
        start += tile_counts[at];
    }
    if (segment == 0) {
        for (int j = 0; j < jobs; ++j) {
            route_job_experts[job + j] = expert;
            route_job_columns[job + j] = j * job_bn;
        }
    }
}

template <bool Adaptive>
__global__ void
sparse_moe_prefill_gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
                                 const int* __restrict__ local_rank, int* __restrict__ packed_index,
                                 const int* __restrict__ tile_bases,
                                 __nv_bfloat16* __restrict__ gathered,
                                 const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int assignment = static_cast<int>(blockIdx.x);
    const int token      = assignment / kTopK;
    const int expert     = ids[assignment];
    const int tile       = token / kSparseMoeRouteTileTokens;
    const int packed =
        tile_bases[static_cast<std::int64_t>(tile) * kExperts + expert] + local_rank[assignment];
    const int k       = static_cast<int>(threadIdx.x) * 8;
    const uint4 value = load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + k);
    store_vec(gathered + static_cast<std::int64_t>(packed) * kHidden + k, value);
    if (threadIdx.x == 0) { packed_index[assignment] = packed; }
}

// Every token has eight assignments, with 256-byte alignment
// for the id and rank planes. One warp scatters the same packet
// to eight slots. Its first strip also writes the inverse map.
constexpr int kGatherThreads = 32;

__global__ __launch_bounds__(kGatherThreads) void gather_token_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
    const int* __restrict__ local_rank, int* __restrict__ packed_index,
    const int* __restrict__ tile_bases, __nv_bfloat16* __restrict__ gathered) {
    static_assert(kTopK == 8 && kHidden % (kGatherThreads * 8) == 0);
    const int token   = blockIdx.x;
    const int first   = blockIdx.x * kTopK;
    const int tile    = token / kSparseMoeRouteTileTokens;
    const int k       = (threadIdx.x + blockIdx.y * kGatherThreads) * 8;
    const uint4 value = load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + k);
    int slots[kTopK];
    static_assert(kTopK % 4 == 0);
#pragma unroll
    for (int j = 0; j < kTopK; j += 4) {
        const int4 e = load_vec<int4>(ids + first + j);
        const int4 l = load_vec<int4>(local_rank + first + j);
        slots[j]     = tile_bases[tile * kExperts + e.x] + l.x;
        slots[j + 1] = tile_bases[tile * kExperts + e.y] + l.y;
        slots[j + 2] = tile_bases[tile * kExperts + e.z] + l.z;
        slots[j + 3] = tile_bases[tile * kExperts + e.w] + l.w;
    }
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        store_vec(gathered + static_cast<std::int64_t>(slots[j]) * kHidden + k, value);
    }
    if (k == 0) {
#pragma unroll
        for (int j = 0; j < kTopK; ++j) packed_index[first + j] = slots[j];
    }
}

bool gather_by_token(int tokens, const DeviceClass& d) {
    // Each token spans eight CTAs. Leave space for neighbouring
    // stages of the route, including the tile and index arrays.
    constexpr auto bytes = (kTopK + 1) * kHidden * sizeof(__nv_bfloat16);
    return tokens >= 2LL * d.sms && tokens * bytes <= class_l2_bytes(d) / 4;
}

// Publishes the packed-column map without moving activations. One thread per assignment, so
// unlike the gather it reads the tile-local rank and writes the inverse map from the same
// thread and never has the two live in one buffer.
template <bool Adaptive>
__global__ void
sparse_moe_prefill_index_kernel(const int* __restrict__ ids, const int* __restrict__ local_rank,
                                int* __restrict__ packed_index, const int* __restrict__ tile_bases,
                                int* __restrict__ packed_token, int assignments,
                                const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int assignment =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (assignment >= assignments) { return; }
    const int token  = assignment / kTopK;
    const int expert = ids[assignment];
    const int tile   = token / kSparseMoeRouteTileTokens;
    const int packed =
        tile_bases[static_cast<std::int64_t>(tile) * kExperts + expert] + local_rank[assignment];
    packed_index[assignment] = packed;
    packed_token[packed]     = token;
}

constexpr int kExpertBM     = 64;
constexpr int kExpertBN     = 64;
constexpr int kExpertBK     = 64;
constexpr int kExpertStages = 2;
// The narrow routed gate/up walks 32 k-tiles per job and stages a 32-column B tile, so six
// stages still fit the 48 KiB static shared limit (49 152 B exactly). The routed down walks
// 8 tiles and the wide plan stages 64 columns; neither has room or reason for more, so both
// keep the two-stage default.
constexpr int kGateUpNarrowStages = 6;
constexpr int kExpertWarps        = 8;
constexpr int kExpertThreads      = 32 * kExpertWarps;

// Two waves of assignments and at most eight tile rows. Both the total
// assignments and job count fit in 16 bits, including the inclusive endpoint.
constexpr int kIndexedRouteTiles = 2 * kExperts / (kTopK * kSparseMoeRouteTileTokens);

// One wave of assignments fits the first row of the tile-bases workspace.
// A live expert's id and first assignment both fit in one byte.
constexpr int kCompactRouteTokens = kExperts / kTopK;
static_assert(kExperts == 256 && kCompactRouteTokens == 32);
static_assert(kCompactRouteTokens % kSparseMoeRouteTileTokens == 0);

// A warp only needs the totals of preceding warps. Replicating that last
// eight-element sum removes the second block handoff in the usual scan.
// A token visits each expert at most once. At most two 32-column jobs or
// one 64-column job can be required in the two waves handled here.
// compact: the map comes from the shared bases, so a short indexed route needs no tile
// bases and their first 256 words describe the work list. One job per nonempty expert,
// a record each, zeros behind them.
template <int Tiles, bool Multi>
__global__ __launch_bounds__(kExpertThreads) void sparse_moe_scan_index_kernel(
    const int* tile_counts, int* __restrict__ tile_bases, int* __restrict__ expert_offsets,
    int* __restrict__ route_job_experts, int* __restrict__ route_job_columns,
    int* __restrict__ route_job_count, int tokens, const int* ids, const int* local_rank,
    int* packed_index, int* packed_token, bool compact) {
    static_assert(Tiles >= 1 && Tiles <= kIndexedRouteTiles && kIndexedRouteTiles == 8);
    static_assert(kExperts == 256 && kSparseMoeRouteTileTokens == 8 && kTopK == 8);
    constexpr int assignments_per_tile = kTopK * kSparseMoeRouteTileTokens;
    constexpr int waves                = (Tiles * assignments_per_tile + kExperts - 1) / kExperts;
    __shared__ int map[Tiles * kExperts];
    __shared__ int totals[8];
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    int address[waves]{}, rank[waves]{};
    // The sentinels go first, the records follow the barriers below.
    if (compact && e < tokens * kTopK) { tile_bases[e] = 0; }
#pragma unroll
    for (int w = 0; w < waves; w++) {
        int slot = e + w * kExperts;
        if (slot < tokens * kTopK) {
            address[w] = (slot / assignments_per_tile) * kExperts + ids[slot];
            rank[w]    = local_rank[slot];
        }
    }
    int counts[Tiles];
#pragma unroll
    for (int j = 0; j < Tiles; j++) counts[j] = tile_counts[j * kExperts + e];
    int prior[Tiles], n = 0;
#pragma unroll
    for (int j = 0; j < Tiles; j++) {
        prior[j] = n;
        n += counts[j];
    }
    const int jobs = (n != 0) + (Multi && n > 32);
    int prefix     = n + (jobs << 16);
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        int v = __shfl_up_sync(kFullWarpMask, prefix, step);
        if (lane >= step) prefix += v;
    }
    if (lane == 31) totals[warp] = prefix;
    __syncthreads();
    int total = lane < warp ? totals[lane] : 0;
#if __CUDA_ARCH__ >= 800
    total = __reduce_add_sync(kFullWarpMask, total);
#else
#    pragma unroll
    for (int i = 4; i; i >>= 1) total += __shfl_xor_sync(kFullWarpMask, total, i);
    total = __shfl_sync(kFullWarpMask, total, 0);
#endif
    prefix += total;
    const int base    = (prefix & 65535) - n;
    const int job     = (prefix >> 16) - jobs;
    expert_offsets[e] = base;
#pragma unroll
    for (int j = 0; j < Tiles; j++) {
        const int at = j * kExperts + e;
        if (!compact) { tile_bases[at] = base + prior[j]; }
        map[at] = base + prior[j];
    }
    // The maps reuse the count plane. All count reads and all shared
    // bases must be complete before the first map write.
    int touched;
    if constexpr (Multi)
        touched = __syncthreads_count(n > 0);
    else {
        __syncthreads();
        touched = prefix >> 16;
    }
    if (e == kExperts - 1) {
        expert_offsets[kExperts] = base + n;
        route_job_count[0]       = prefix >> 16;
        route_job_count[1]       = touched;
    }
#pragma unroll
    for (int w = 0; w < waves; w++) {
        int slot = e + w * kExperts;
        if (slot < tokens * kTopK) {
            int packed           = map[address[w]] + rank[w];
            packed_index[slot]   = packed;
            packed_token[packed] = slot / kTopK;
        }
    }
    if (compact) {
        if (jobs) { tile_bases[job] = e | (base << 8) | (n << 16); }
        return;
    }
    if (jobs) {
        route_job_experts[job] = e;
        route_job_columns[job] = 0;
    }
    if (Multi && jobs == 2) {
        route_job_experts[job + 1] = e;
        route_job_columns[job + 1] = 32;
    }
}

// A token selects each expert at most once. A bit per token represents all
// of one expert's assignments, including their order across both route tiles.
// A job holds at least 32 columns so a touched expert always needs one job.
// compact: the work list as sparse_moe_scan_index_kernel leaves it for the NVFP4 tiles,
// records in tile_bases and zeros behind them, in place of the bases and the job planes.
template <int Warps>
__global__ __launch_bounds__(Warps * 32, 1) void sparse_moe_prefill_small_route_kernel(
    const float* __restrict__ scores, int* __restrict__ ids, float* __restrict__ alpha,
    float* __restrict__ shared_scale, int* __restrict__ local_rank, int* tile_counts,
    int* __restrict__ tile_bases, int* __restrict__ expert_offsets,
    int* __restrict__ route_job_experts, int* __restrict__ route_job_columns,
    int* __restrict__ route_job_count, int* packed_index, int* packed_token, int tokens,
    bool compact) {
    static_assert(Warps == 8 || Warps == 16);
    static_assert(kExperts == 256 && kTopK == 8 && kSparseMoeRouteTileTokens == 8);
    __shared__ unsigned presence[kExperts];
    __shared__ int bases[kExperts];
    __shared__ int totals[kExperts / 32];
    __shared__ float logits[Warps][kTopK];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < kExperts) { presence[tid] = 0; }
    // The sentinels go first, the records follow the barriers below.
    if (compact && tid < tokens * kTopK) { tile_bases[tid] = 0; }
    __syncthreads();

    int id = 0;
    if (warp < tokens) {
        id =
            sparse_moe_select_prefill(scores + warp * kSparseMoeRouterScoreRows, ids + warp * kTopK,
                                      alpha + warp * kTopK, shared_scale + warp, logits[warp]);
        if (lane < kTopK) { atomicOr(&presence[id], 1U << warp); }
    }
    __syncthreads();

    // The low half scans at most 128 assignments. There is no carry into
    // the high half, which scans the number of nonempty experts.
    unsigned mask = 0;
    int count     = 0;
    int running   = 0;
    if (tid < kExperts) {
        mask    = presence[tid];
        count   = __popc(mask);
        running = count + ((count != 0) << 16);
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const int other = __shfl_up_sync(kFullWarpMask, running, step);
            if (lane >= step) { running += other; }
        }
        if (lane == 31) { totals[warp] = running; }
    }
    __syncthreads();
    if (tid < kExperts) {
        // Only lane zero's eight-lane sum is needed.
        int total = lane < warp ? totals[lane] : 0;
#pragma unroll
        for (int step = 4; step; step /= 2) {
            total += __shfl_xor_sync(kFullWarpMask, total, step);
        }
        running += __shfl_sync(kFullWarpMask, total, 0);
        const int base      = (running & 0xffff) - count;
        const int jobs      = running >> 16;
        bases[tid]          = base;
        expert_offsets[tid] = base;
#pragma unroll
        for (int j = 0; j < Warps / kSparseMoeRouteTileTokens; ++j) {
            const int shift = j * kSparseMoeRouteTileTokens;
            const int at    = j * kExperts + tid;
            tile_counts[at] = __popc((mask >> shift) & 0xffU);
            if (!compact) { tile_bases[at] = base + __popc(mask & ((1U << shift) - 1)); }
        }
        if (count > 0 && compact) {
            tile_bases[jobs - 1] = tid | (base << 8) | (count << 16);
        } else if (count > 0) {
            route_job_experts[jobs - 1] = tid;
            route_job_columns[jobs - 1] = 0;
        }
        if (tid == kExperts - 1) {
            expert_offsets[kExperts] = base + count;
            route_job_count[0]       = jobs;
            route_job_count[1]       = jobs;
        }
    }

    // Both maps reuse the prefix of tile_counts. Finish all writes to that
    // plane and publish the shared bases before any lane writes a map.
    __syncthreads();
    if (warp < tokens && lane < kTopK) {
        const int slot       = warp * kTopK + lane;
        const unsigned prior = presence[id] & ((1U << warp) - 1);
        const int at         = bases[id] + __popc(prior);
        local_rank[slot]     = __popc(prior >> (warp & ~7));
        packed_index[slot]   = at;
        packed_token[at]     = warp;
    }
}

// Upper bound on the persistent grid. The routed GEMMs stride their work list by gridDim.x,
// so any positive grid is correct. This is a queued CTA budget, not simultaneous residency, and
// not an SM count: a CTA count fitted on two boards, the same on every board. It began as 32 CTAs
// an SM of the RTX 5090 (5440); 32 an SM of an RTX 5080 (2688) measured 1.2-1.5 % slower on the
// Q4/Q5 routed prefill at T=1024-4096 and equal on NVFP4, so the 5080 keeps 5440 too.
constexpr int kPrefillMaxBlocks = 5440;

// The narrow routed gate/up ships in both depths and the route picks one. A job is one nonempty
// column tile of one expert, so more than one job per touched expert means an expert's rows
// outgrow a tile and its neighbouring jobs re-read the weights it already pulled in. Those reads
// hit L2, there is no latency left to hide, and the deep pipeline is left paying its 24 KiB of
// extra shared memory, which cuts the blocks resident on an SM from three to two. Both counts
// are built on the device by the scan, so the choice is made there: both shapes are launched
// over the same work list and each leaves at once unless the route picked it. The adaptive path
// below already dispatches off this same counter.
enum class GateUpRoute { Any, Spread, Packed };
// Where the two depths swap is measured, and it is measured on the server rather than on the
// operator fixture, because the two disagree by about six times. A round-robin fixture that
// walks the ratio continuously from 1.0 to 2.0 puts the crossing at 1.56 to 1.58 with a warm
// L2 and at 1.68 to 1.95 with a cold one, over expert counts 64, 96, 128 and 176. The server
// sits on the cold side: sweeping the threshold through the product at 1.5, 1.5625, 1.625,
// 1.75 and 2.0, prefill is fastest at 7/4, and the two warm-cache candidates are the worst of
// the five. Against 2/1 the move is worth 0.10 to 0.17 points of server prefill on prompts below
// the wide-plan bound, over two four-pass runs, against +0.01 to +0.02 above it, which is the
// null control the same runs carry.
constexpr int kGateUpDeepJobsNum = 7;
constexpr int kGateUpDeepJobsDen = 4;

template <int ExpertWarps, int ExpertBN, int Stages = kExpertStages,
          GateUpRoute Route = GateUpRoute::Any>
__global__ __launch_bounds__(ExpertWarps * 32, 3) void sparse_moe_prefill_q4_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ packed_token,
    const int* __restrict__ expert_offsets, const int* __restrict__ route_job_experts,
    const int* __restrict__ route_job_columns, const int* __restrict__ route_job_count,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ activation) {
    if constexpr (Route != GateUpRoute::Any) {
        const bool spread =
            route_job_count[0] * kGateUpDeepJobsDen < kGateUpDeepJobsNum * route_job_count[1];
        if (spread != (Route == GateUpRoute::Spread)) { return; }
    }
    constexpr int ExpertThreads = ExpertWarps * 32;
    constexpr int GroupsPerRow  = kHidden / 64;
    constexpr int WarpCols      = ExpertBN / ExpertWarps;
    constexpr int WarpNT        = WarpCols / 8;
    constexpr int StageChunks   = kExpertBK / 8;
    constexpr int StageIters    = ExpertBN * StageChunks / ExpertThreads;
    static_assert(ExpertBN % ExpertWarps == 0 && WarpCols % 8 == 0);
    static_assert(StageIters * ExpertThreads == ExpertBN * StageChunks,
                  "the staging loop is unrolled, so every thread must take the same column count");
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[Stages][ExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[Stages][kExpertBM * 32];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * GroupsPerRow * 2];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int a_mat          = lane >> 3;
    const int a_rin          = lane & 7;
    const int a_rowoff       = a_rin + ((a_mat & 1) << 3);
    const int a_coloff       = (a_mat >> 1) << 3;
    const int b_rin          = lane & 7;
    const int b_koff         = ((lane >> 3) & 1) << 3;
    const int gid            = lane >> 2;
    const int lid            = lane & 3;
    constexpr int row_blocks = kIntermediate / (kExpertBM / 2);
    const int total_work     = *route_job_count * row_blocks;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / row_blocks;
        const int row_block   = work - route_job * row_blocks;
        const int expert      = route_job_experts[route_job];
        const int logical0    = row_block * (kExpertBM / 2);
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job];
        const int cols        = count - column_base < ExpertBN ? count - column_base : ExpertBN;
        // A thread stages the same columns of all kHidden / kExpertBK tiles, so it resolves their
        // rows once for the whole job instead of reading the map and redoing the row multiply per
        // tile. A column past the tile is clamped onto a live one and then zero-filled.
        // ptxas allots exactly 80 registers per thread at __launch_bounds__(256, 3) on
        // sm_120a and this kernel now uses all of them, so widening this array spills.
        const __nv_bfloat16* src_row[StageIters];
#pragma unroll
        for (int i = 0; i < StageIters; ++i) {
            const int col = (tid + i * ExpertThreads) / StageChunks;
            const int row = packed_token[col < cols ? begin + column_base + col : begin];
            src_row[i]    = x + static_cast<std::int64_t>(row) * kHidden;
        }
        float acc[4][WarpNT][4] = {};

        auto global_row = [&](int local_row) {
            const int logical = logical0 + (local_row & (kExpertBM / 2 - 1));
            return expert * 1024 + logical + (local_row >= kExpertBM / 2 ? kIntermediate : 0);
        };

        auto stage_scales = [&] {
            constexpr int ScaleBytesPerRow = GroupsPerRow * 2;
            constexpr int ChunksPerRow     = ScaleBytesPerRow / 16;
            for (int item = tid; item < kExpertBM * ChunksPerRow; item += ExpertThreads) {
                const int row   = item / ChunksPerRow;
                const int chunk = item - row * ChunksPerRow;
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row(row)) * GroupsPerRow + chunk * 8;
                cp_async<16, Cache::cg>(&Sr[row * ScaleBytesPerRow + chunk * 16], &scales[gi * 2]);
            }
        };

        auto stage_inputs = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
#pragma unroll
            for (int i = 0; i < StageIters; ++i) {
                const int item = tid + i * ExpertThreads;
                const int col  = item / StageChunks;
                const int k8   = item - col * StageChunks;
                auto* dst      = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                cp_async_zfill<16, Cache::cg>(dst, src_row[i] + k0 + k8 * 8, col < cols ? 16 : 0);
            }

            const int group = kt;
            for (int item = tid; item < kExpertBM * 2; item += ExpertThreads) {
                const int row  = item >> 1;
                const int half = item & 1;
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row(row)) * GroupsPerRow + group;
                cp_async<16, Cache::cg>(&Cr[stage][row * 32 + half * 16],
                                        &codes[gi * 32 + half * 16]);
            }
        };

        auto decode_weight = [&](int stage) {
            constexpr int CodeChunksPerRow = Q4RowSplitStorage::kCodeBytesPerGroup / 4;
            static_assert(CodeChunksPerRow * 8 == kExpertBK,
                          "a row of codes must decode to exactly the tile's k width");
            for (int item = tid; item < kExpertBM * CodeChunksPerRow; item += ExpertThreads) {
                const int row   = item / CodeChunksPerRow;
                const int chunk = item - row * CodeChunksPerRow;
                unsigned decoded[4];
                Q4MmaDecodeAtom::decode_eight(
                    *reinterpret_cast<const unsigned*>(&Cr[stage][row * 32 + chunk * 4]), decoded);
                store_vec(&As[row * kExpertBK + gemm_swz64(row, chunk * 8)],
                          make_int4(static_cast<int>(decoded[0]), static_cast<int>(decoded[1]),
                                    static_cast<int>(decoded[2]), static_cast<int>(decoded[3])));
            }
        };

        stage_scales();
        cp_commit();
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            stage_inputs(stage, stage);
            cp_commit();
        }

#pragma unroll 1
        for (int kt = 0; kt < kHidden / kExpertBK; ++kt) {
            const int stage = kt % Stages;
            cp_wait<Stages - 1>();
            __syncthreads();
            decode_weight(stage);
            __syncthreads();

            if (warp * WarpCols < cols) {
                float partial[4][WarpNT][4] = {};
#pragma unroll
                for (int ki = 0; ki < kExpertBK / 16; ++ki) {
                    unsigned af[4][4];
                    unsigned bf[WarpNT][2];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = mi * 16 + a_rowoff;
                        const int col = ki * 16 + a_coloff;
                        ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    smem_addr(&As[row * kExpertBK + gemm_swz64(row, col)]));
                    }
#pragma unroll
                    for (int ni = 0; ni < WarpNT; ++ni) {
                        const int brow = warp * WarpCols + ni * 8 + b_rin;
                        const int bcol = ki * 16 + b_koff;
                        ldmatrix_x2(
                            bf[ni][0], bf[ni][1],
                            smem_addr(&Bs[stage][brow * kExpertBK + gemm_swz64(brow, bcol)]));
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            mma_bf16(partial[mi][ni][0], partial[mi][ni][1], partial[mi][ni][2],
                                     partial[mi][ni][3], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                     bf[ni][0], bf[ni][1]);
                        }
                    }
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int row0 = mi * 16 + gid;
                    const int row1 = row0 + 8;
                    float scale0 =
                        lid == 0
                            ? __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
                                  &Sr[(row0 * GroupsPerRow + kt) * 2])))
                            : 0.0f;
                    float scale1 =
                        lid == 0
                            ? __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
                                  &Sr[(row1 * GroupsPerRow + kt) * 2])))
                            : 0.0f;
                    scale0 = __shfl_sync(0xffffffffu, scale0, gid * 4);
                    scale1 = __shfl_sync(0xffffffffu, scale1, gid * 4);
#pragma unroll
                    for (int ni = 0; ni < WarpNT; ++ni) {
                        acc[mi][ni][0] = fmaf(partial[mi][ni][0], scale0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(partial[mi][ni][1], scale0, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(partial[mi][ni][2], scale1, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(partial[mi][ni][3], scale1, acc[mi][ni][3]);
                    }
                }
            }

            __syncthreads();
            const int next = kt + Stages;
            if (next < kHidden / kExpertBK) { stage_inputs(stage, next); }
            cp_commit();
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * WarpCols < cols) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row0 = logical0 + mi * 16 + gid;
                const int row1 = row0 + 8;
#pragma unroll
                for (int ni = 0; ni < WarpNT; ++ni) {
                    const int col0       = begin + column_base + warp * WarpCols + ni * 8 + 2 * lid;
                    const int col1       = col0 + 1;
                    const int local_col0 = warp * WarpCols + ni * 8 + 2 * lid;
                    const int local_col1 = local_col0 + 1;
                    if (local_col0 < cols) {
                        activation[static_cast<std::int64_t>(col0) * kIntermediate + row0] =
                            __float2bfloat16_rn(silu(acc[mi][ni][0]) * acc[mi + 2][ni][0]);
                        activation[static_cast<std::int64_t>(col0) * kIntermediate + row1] =
                            __float2bfloat16_rn(silu(acc[mi][ni][2]) * acc[mi + 2][ni][2]);
                    }
                    if (local_col1 < cols) {
                        activation[static_cast<std::int64_t>(col1) * kIntermediate + row0] =
                            __float2bfloat16_rn(silu(acc[mi][ni][1]) * acc[mi + 2][ni][1]);
                        activation[static_cast<std::int64_t>(col1) * kIntermediate + row1] =
                            __float2bfloat16_rn(silu(acc[mi][ni][3]) * acc[mi + 2][ni][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// A warp covers four rows of eight lanes. Each group of four lanes reads
// one scale at the same shared address. Eight consecutive codes stay inside
// the group and inside a single aligned vector after the swizzle.
__device__ __forceinline__ void expand_q8_expert_tile(__nv_bfloat16* dest,
                                                      const std::uint8_t* codes,
                                                      const std::uint8_t* scales, int kt) {
    constexpr int groups_per_tile   = kExpertBK / 32;
    constexpr int scale_cache_tiles = 8 / groups_per_tile;
    const int scale_offset          = (kt % scale_cache_tiles) * groups_per_tile * 2;
#pragma unroll
    for (int item = static_cast<int>(threadIdx.x); item < kExpertBM * (kExpertBK / 8);
         item += kExpertThreads) {
        const int row = item / (kExpertBK / 8);
        const int col = (item % (kExpertBK / 8)) * 8;
        const auto scale =
            __half2float(load_vec<__half>(&scales[row * 16 + scale_offset + 2 * (col / 32)]));
        const auto bytes = load_vec<uint2>(&codes[row * kExpertBK + col]);
        unsigned weights[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned code = (pair < 2 ? bytes.x : bytes.y) >> (16 * (pair & 1));
            const int q0        = static_cast<int>(static_cast<std::int8_t>(code));
            const int q1        = static_cast<int>(static_cast<std::int8_t>(code >> 8));
            weights[pair] =
                pack_bf16x2(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
        }
        store_vec(&dest[row * kExpertBK + gemm_swz64(row, col)],
                  make_uint4(weights[0], weights[1], weights[2], weights[3]));
    }
}

// Use the original schedule beyond one column tile or eight
// independent warp tiles per SM.
bool short_shared_gate(int tokens, int sms) {
    return NINFERNO_BUILD_ARCH >= 80 && tokens <= 64 && 4 * ((tokens + 7) / 8) <= sms;
}

__global__ __launch_bounds__(32) void shared_gate_packet(const __nv_bfloat16* __restrict__ input,
                                                         int tokens,
                                                         const std::uint8_t* __restrict__ codes,
                                                         const std::uint8_t* __restrict__ scales,
                                                         __nv_bfloat16* __restrict__ activation) {
    const int row0 = 16 * blockIdx.x;
    float a[2][4]  = {};
    q8_warp_pair<kHidden, kIntermediate, 1, 4>(input, tokens, codes, scales, row0, a);
    const int m = threadIdx.x / 4, p = threadIdx.x % 4;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int c = blockIdx.y * 8 + 2 * p + (i & 1);
        if (c < tokens)
            activation[c * kIntermediate + row0 + m + (i / 2) * 8] =
                __float2bfloat16_rn(silu(a[0][i]) * a[1][i]);
    }
}
template <bool Routed, bool Adaptive = false>
__global__ __launch_bounds__(kExpertThreads, 1) void sparse_moe_prefill_q8_gate_up_kernel(
    const __nv_bfloat16* __restrict__ input, const int* __restrict__ expert_offsets,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ activation, int tokens, const int* __restrict__ route_job_count) {
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kExpertStages][kExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[kExpertBM * kExpertBK];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * 16];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int expert   = Routed ? static_cast<int>(blockIdx.y) : 0;
    const int logical0 = static_cast<int>(blockIdx.x) * (kExpertBM / 2);
    const int begin    = Routed ? expert_offsets[expert] : static_cast<int>(blockIdx.y) * kExpertBN;
    const int count    = Routed ? expert_offsets[expert + 1] - begin
                                : (tokens - begin < kExpertBN ? tokens - begin : kExpertBN);
    if (count <= 0) { return; }

    const int a_mat              = lane >> 3;
    const int a_rin              = lane & 7;
    const int a_rowoff           = a_rin + ((a_mat & 1) << 3);
    const int a_coloff           = (a_mat >> 1) << 3;
    const int b_rin              = lane & 7;
    const int b_koff             = ((lane >> 3) & 1) << 3;
    const int gid                = lane >> 2;
    const int lid                = lane & 3;
    constexpr int groups_per_row = kHidden / 32;

    const int column_iterations = Routed ? (count + kExpertBN - 1) / kExpertBN : 1;
    for (int iteration = 0; iteration < column_iterations; ++iteration) {
        const int column_base = iteration * kExpertBN;
        const int cols        = count - column_base < kExpertBN ? count - column_base : kExpertBN;
        float acc[4][4]       = {};

        auto global_row = [&](int local_row) {
            const int logical = logical0 + (local_row & (kExpertBM / 2 - 1));
            const int row     = logical + (local_row >= kExpertBM / 2 ? kIntermediate : 0);
            return (Routed ? expert * 1024 : 0) + row;
        };

        auto stage_x = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
            for (int item = tid; item < kExpertBN * (kExpertBK / 8); item += kExpertThreads) {
                const int col        = item / (kExpertBK / 8);
                const int k8         = item - col * (kExpertBK / 8);
                const int source_col = begin + column_base + col;
                auto* dst            = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                const auto* src =
                    input + static_cast<std::int64_t>(col < cols ? source_col : begin) * kHidden +
                    k0 + k8 * 8;
                cp_async_zfill<16, Cache::cg>(dst, src, col < cols ? 16 : 0);
            }
        };

        auto stage_weight = [&](int kt) {
            constexpr int groups_per_tile   = kExpertBK / 32;
            constexpr int scale_cache_tiles = 8 / groups_per_tile;
            const int group0                = kt * groups_per_tile;
            for (int item = tid; item < kExpertBM * (kExpertBK / 16); item += kExpertThreads) {
                const int row   = item / (kExpertBK / 16);
                const int chunk = item - row * (kExpertBK / 16);
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row(row)) * groups_per_row + group0;
                cp_async<16, Cache::cg>(&Cr[row * kExpertBK + chunk * 16],
                                        &codes[gi * 32 + chunk * 16]);
            }
            if ((kt % scale_cache_tiles) == 0) {
                for (int row = tid; row < kExpertBM; row += kExpertThreads) {
                    const std::int64_t gi =
                        static_cast<std::int64_t>(global_row(row)) * groups_per_row + group0;
                    cp_async<16, Cache::cg>(&Sr[row * 16], &scales[gi * 2]);
                }
            }
        };

        auto decode_weight = [&](int kt) {
            constexpr int groups_per_tile   = kExpertBK / 32;
            constexpr int scale_cache_tiles = 8 / groups_per_tile;
            const int scale_offset          = (kt % scale_cache_tiles) * groups_per_tile * 2;
            const int half                  = lane >> 4;
            const int half_lane             = lane & 15;
            for (int row_pair = warp * 2; row_pair < kExpertBM; row_pair += kExpertWarps * 2) {
                const int row = row_pair + half;
                unsigned scale_pair =
                    half_lane == 0
                        ? *reinterpret_cast<const std::uint32_t*>(&Sr[row * 16 + scale_offset])
                        : 0;
                scale_pair = __shfl_sync(0xffffffffu, scale_pair, half * 16);
#pragma unroll
                for (int group = 0; group < groups_per_tile; ++group) {
                    const float scale = __half2float(__ushort_as_half(
                        static_cast<std::uint16_t>((scale_pair >> (group * 16)) & 0xffffu)));
                    const int col     = group * 32 + half_lane * 2;
                    const std::uint16_t packed =
                        *reinterpret_cast<const std::uint16_t*>(&Cr[row * kExpertBK + col]);
                    const int q0 = static_cast<int>(static_cast<std::int8_t>(packed & 0xffu));
                    const int q1 = static_cast<int>(static_cast<std::int8_t>(packed >> 8));
                    const __nv_bfloat162 value = __floats2bfloat162_rn(
                        static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
                    store_vec(&As[row * kExpertBK + gemm_swz64(row, col)], value);
                }
            }
        };

        stage_x(0, 0);
        stage_weight(0);
        cp_commit();

#pragma unroll 4
        for (int kt = 0; kt < kHidden / kExpertBK; ++kt) {
            const int stage = kt & 1;
            cp_wait<0>();
            __syncthreads();
            // Keep the routed stream on its pair schedule. With many
            // different experts the larger transactions lost on the long
            // K2048 weight stream, even at the same occupancy.
            if constexpr (Routed) {
                decode_weight(kt);
            } else {
                expand_q8_expert_tile(As, Cr, Sr, kt);
            }
            __syncthreads();

            const int next = kt + 1;
            if (next < kHidden / kExpertBK) {
                stage_x(next & 1, next);
                stage_weight(next);
                cp_commit();
            }

            if (warp * 8 < cols) {
                unsigned af[2][4][4];
                unsigned bf[2][2];
                auto load_fragments = [&](int slot, int ki) {
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = mi * 16 + a_rowoff;
                        const int col = ki * 16 + a_coloff;
                        ldmatrix_x4(af[slot][mi][0], af[slot][mi][1], af[slot][mi][2],
                                    af[slot][mi][3],
                                    smem_addr(&As[row * kExpertBK + gemm_swz64(row, col)]));
                    }
                    const int brow = warp * 8 + b_rin;
                    const int bcol = ki * 16 + b_koff;
                    ldmatrix_x2(bf[slot][0], bf[slot][1],
                                smem_addr(&Bs[stage][brow * kExpertBK + gemm_swz64(brow, bcol)]));
                };
                load_fragments(0, 0);
#pragma unroll
                for (int ki = 0; ki < kExpertBK / 16; ++ki) {
                    const int slot = ki & 1;
                    if (ki + 1 < kExpertBK / 16) { load_fragments(slot ^ 1, ki + 1); }
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        mma_bf16(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3], af[slot][mi][0],
                                 af[slot][mi][1], af[slot][mi][2], af[slot][mi][3], bf[slot][0],
                                 bf[slot][1]);
                    }
                }
            }
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * 8 < cols) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row0       = logical0 + mi * 16 + gid;
                const int row1       = row0 + 8;
                const int col0       = begin + column_base + warp * 8 + 2 * lid;
                const int col1       = col0 + 1;
                const int local_col0 = warp * 8 + 2 * lid;
                const int local_col1 = local_col0 + 1;
                if (local_col0 < cols) {
                    activation[static_cast<std::int64_t>(col0) * kIntermediate + row0] =
                        __float2bfloat16_rn(silu(acc[mi][0]) * acc[mi + 2][0]);
                    activation[static_cast<std::int64_t>(col0) * kIntermediate + row1] =
                        __float2bfloat16_rn(silu(acc[mi][2]) * acc[mi + 2][2]);
                }
                if (local_col1 < cols) {
                    activation[static_cast<std::int64_t>(col1) * kIntermediate + row0] =
                        __float2bfloat16_rn(silu(acc[mi][1]) * acc[mi + 2][1]);
                    activation[static_cast<std::int64_t>(col1) * kIntermediate + row1] =
                        __float2bfloat16_rn(silu(acc[mi][3]) * acc[mi + 2][3]);
                }
            }
        }
        __syncthreads();
    }
}

struct Q5DownMma {
    static constexpr int kCodeBytes    = Q5RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kHighBytes    = Q5RowSplitStorage::kHighBytesPerGroup;
    static constexpr int kHighPerChunk = Q5RowSplitStorage::kHighBytesPerChunk;

    __device__ static __forceinline__ void
    decode_eight(unsigned word, const std::uint8_t* high_chunk, float scale, unsigned (&out)[4]) {
        Q5MmaDecodeAtom::decode_eight(word, high_chunk, scale, out);
    }
};

struct Q6DownMma {
    static constexpr int kCodeBytes    = Q6RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kHighBytes    = Q6RowSplitStorage::kHighBytesPerGroup;
    static constexpr int kHighPerChunk = Q6RowSplitStorage::kHighBytesPerChunk;

    __device__ static __forceinline__ void
    decode_eight(unsigned word, const std::uint8_t* high_chunk, float scale, unsigned (&out)[4]) {
        Q6MmaDecodeAtom::decode_eight(word, high_chunk, scale, out);
    }
};

template <class Codec, int ExpertWarps, int ExpertBN>
__global__ __launch_bounds__(ExpertWarps * 32, 3) void sparse_moe_prefill_qx_down_kernel(
    const __nv_bfloat16* __restrict__ activation, const int* __restrict__ expert_offsets,
    const int* __restrict__ route_job_experts, const int* __restrict__ route_job_columns,
    const int* __restrict__ route_job_count, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ output) {
    constexpr int ExpertThreads = ExpertWarps * 32;
    constexpr int GroupsPerRow  = kIntermediate / 64;
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kExpertStages][ExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[kExpertStages][kExpertBM * 32];
    __shared__ __align__(16) std::uint8_t Hr[kExpertStages][kExpertBM * Codec::kHighBytes];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * GroupsPerRow * 2];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int a_mat          = lane >> 3;
    const int a_rin          = lane & 7;
    const int a_rowoff       = a_rin + ((a_mat & 1) << 3);
    const int a_coloff       = (a_mat >> 1) << 3;
    const int b_rin          = lane & 7;
    const int b_koff         = ((lane >> 3) & 1) << 3;
    const int gid            = lane >> 2;
    const int lid            = lane & 3;
    constexpr int row_blocks = kHidden / kExpertBM;
    const int total_work     = *route_job_count * row_blocks;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / row_blocks;
        const int row_block   = work - route_job * row_blocks;
        const int expert      = route_job_experts[route_job];
        const int row0        = row_block * kExpertBM;
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job];
        const int cols        = count - column_base < ExpertBN ? count - column_base : ExpertBN;
        float acc[4][4]       = {};

        auto stage_scales = [&] {
            for (int row = tid; row < kExpertBM; row += ExpertThreads) {
                const int global_row  = expert * kHidden + row0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(global_row) * GroupsPerRow;
                cp_async<16, Cache::cg>(&Sr[row * GroupsPerRow * 2], &scales[gi * 2]);
            }
        };

        auto stage_inputs = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
            for (int item = tid; item < ExpertBN * (kExpertBK / 8); item += ExpertThreads) {
                const int col        = item / (kExpertBK / 8);
                const int k8         = item - col * (kExpertBK / 8);
                const int packed_col = begin + column_base + col;
                auto* dst            = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                const auto* src =
                    activation +
                    static_cast<std::int64_t>(col < cols ? packed_col : begin) * kIntermediate +
                    k0 + k8 * 8;
                cp_async_zfill<16, Cache::cg>(dst, src, col < cols ? 16 : 0);
            }

            for (int item = tid; item < kExpertBM * 2; item += ExpertThreads) {
                const int row         = item >> 1;
                const int half        = item & 1;
                const int global_row  = expert * kHidden + row0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(global_row) * GroupsPerRow + kt;
                cp_async<16, Cache::cg>(&Cr[stage][row * 32 + half * 16],
                                        &codes[gi * 32 + half * 16]);
            }
            for (int row = tid; row < kExpertBM; row += ExpertThreads) {
                const int global_row  = expert * kHidden + row0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(global_row) * GroupsPerRow + kt;
                if constexpr (Codec::kHighBytes == 8) {
                    cp_async<8>(&Hr[stage][row * Codec::kHighBytes], &high[gi * Codec::kHighBytes]);
                } else {
                    cp_async<16, Cache::cg>(&Hr[stage][row * Codec::kHighBytes],
                                            &high[gi * Codec::kHighBytes]);
                }
            }
        };

        auto decode_weight = [&](int stage, int kt) {
            constexpr int CodeChunksPerRow = Codec::kCodeBytes / 4;
            constexpr int HighPerChunk     = Codec::kHighPerChunk;
            static_assert(CodeChunksPerRow * 8 == kExpertBK,
                          "a row of codes must decode to exactly the tile's k width");
            for (int item = tid; item < kExpertBM * CodeChunksPerRow; item += ExpertThreads) {
                const int row     = item / CodeChunksPerRow;
                const int chunk   = item - row * CodeChunksPerRow;
                const float scale = __half2float(__ushort_as_half(
                    *reinterpret_cast<const std::uint16_t*>(&Sr[(row * GroupsPerRow + kt) * 2])));
                unsigned decoded[4];
                Codec::decode_eight(
                    *reinterpret_cast<const unsigned*>(&Cr[stage][row * 32 + chunk * 4]),
                    &Hr[stage][row * Codec::kHighBytes + chunk * HighPerChunk], scale, decoded);
                store_vec(&As[row * kExpertBK + gemm_swz64(row, chunk * 8)],
                          make_int4(static_cast<int>(decoded[0]), static_cast<int>(decoded[1]),
                                    static_cast<int>(decoded[2]), static_cast<int>(decoded[3])));
            }
        };

        stage_scales();
        cp_commit();
#pragma unroll
        for (int stage = 0; stage < kExpertStages; ++stage) {
            stage_inputs(stage, stage);
            cp_commit();
        }

#pragma unroll
        for (int kt = 0; kt < kIntermediate / kExpertBK; ++kt) {
            const int stage = kt & 1;
            cp_wait<kExpertStages - 1>();
            __syncthreads();
            decode_weight(stage, kt);
            __syncthreads();

            if (warp * 8 < cols) {
#pragma unroll
                for (int ki = 0; ki < kExpertBK / 16; ++ki) {
                    unsigned af[4][4];
                    unsigned bf[2];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = mi * 16 + a_rowoff;
                        const int col = ki * 16 + a_coloff;
                        ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    smem_addr(&As[row * kExpertBK + gemm_swz64(row, col)]));
                    }
                    const int brow = warp * 8 + b_rin;
                    const int bcol = ki * 16 + b_koff;
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&Bs[stage][brow * kExpertBK + gemm_swz64(brow, bcol)]));
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        mma_bf16(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3], af[mi][0],
                                 af[mi][1], af[mi][2], af[mi][3], bf[0], bf[1]);
                    }
                }
            }

            __syncthreads();
            const int next = kt + kExpertStages;
            if (next < kIntermediate / kExpertBK) { stage_inputs(stage, next); }
            cp_commit();
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * 8 < cols) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int output_row0 = row0 + mi * 16 + gid;
                const int output_row1 = output_row0 + 8;
                const int col0        = begin + column_base + warp * 8 + 2 * lid;
                const int col1        = col0 + 1;
                const int local_col0  = warp * 8 + 2 * lid;
                const int local_col1  = local_col0 + 1;
                if (local_col0 < cols) {
                    output[static_cast<std::int64_t>(col0) * kHidden + output_row0] =
                        __float2bfloat16_rn(acc[mi][0]);
                    output[static_cast<std::int64_t>(col0) * kHidden + output_row1] =
                        __float2bfloat16_rn(acc[mi][2]);
                }
                if (local_col1 < cols) {
                    output[static_cast<std::int64_t>(col1) * kHidden + output_row0] =
                        __float2bfloat16_rn(acc[mi][1]);
                    output[static_cast<std::int64_t>(col1) * kHidden + output_row1] =
                        __float2bfloat16_rn(acc[mi][3]);
                }
            }
        }
        __syncthreads();
    }
}

template <bool Routed, bool Adaptive = false>
__global__ __launch_bounds__(kExpertThreads, 1) void sparse_moe_prefill_q8_down_kernel(
    const __nv_bfloat16* __restrict__ input, const int* __restrict__ expert_offsets,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ grouped_output, const float* __restrict__ routed_sum,
    const float* __restrict__ shared_scale, __nv_bfloat16* __restrict__ destination, int tokens,
    const int* __restrict__ route_job_count) {
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kExpertStages][kExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[kExpertBM * kExpertBK];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * 16];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int expert = Routed ? static_cast<int>(blockIdx.y) : 0;
    const int row0   = static_cast<int>(blockIdx.x) * kExpertBM;
    const int begin  = Routed ? expert_offsets[expert] : static_cast<int>(blockIdx.y) * kExpertBN;
    const int count  = Routed ? expert_offsets[expert + 1] - begin
                              : (tokens - begin < kExpertBN ? tokens - begin : kExpertBN);
    if (count <= 0) { return; }

    const int a_mat              = lane >> 3;
    const int a_rin              = lane & 7;
    const int a_rowoff           = a_rin + ((a_mat & 1) << 3);
    const int a_coloff           = (a_mat >> 1) << 3;
    const int b_rin              = lane & 7;
    const int b_koff             = ((lane >> 3) & 1) << 3;
    const int gid                = lane >> 2;
    const int lid                = lane & 3;
    constexpr int groups_per_row = kIntermediate / 32;

    const int column_iterations = Routed ? (count + kExpertBN - 1) / kExpertBN : 1;
    for (int iteration = 0; iteration < column_iterations; ++iteration) {
        const int column_base = iteration * kExpertBN;
        const int cols        = count - column_base < kExpertBN ? count - column_base : kExpertBN;
        float acc[4][4]       = {};

        auto stage_x = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
            for (int item = tid; item < kExpertBN * (kExpertBK / 8); item += kExpertThreads) {
                const int col        = item / (kExpertBK / 8);
                const int k8         = item - col * (kExpertBK / 8);
                const int source_col = begin + column_base + col;
                auto* dst            = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                const auto* src =
                    input +
                    static_cast<std::int64_t>(col < cols ? source_col : begin) * kIntermediate +
                    k0 + k8 * 8;
                cp_async_zfill<16, Cache::cg>(dst, src, col < cols ? 16 : 0);
            }
        };

        auto stage_weight = [&](int kt) {
            constexpr int groups_per_tile   = kExpertBK / 32;
            constexpr int scale_cache_tiles = 8 / groups_per_tile;
            const int group0                = kt * groups_per_tile;
            for (int item = tid; item < kExpertBM * (kExpertBK / 16); item += kExpertThreads) {
                const int row        = item / (kExpertBK / 16);
                const int chunk      = item - row * (kExpertBK / 16);
                const int global_row = (Routed ? expert * kHidden : 0) + row0 + row;
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row) * groups_per_row + group0;
                cp_async<16, Cache::cg>(&Cr[row * kExpertBK + chunk * 16],
                                        &codes[gi * 32 + chunk * 16]);
            }
            if ((kt % scale_cache_tiles) == 0) {
                for (int row = tid; row < kExpertBM; row += kExpertThreads) {
                    const int global_row = (Routed ? expert * kHidden : 0) + row0 + row;
                    const std::int64_t gi =
                        static_cast<std::int64_t>(global_row) * groups_per_row + group0;
                    cp_async<16, Cache::cg>(&Sr[row * 16], &scales[gi * 2]);
                }
            }
        };


        stage_x(0, 0);
        stage_weight(0);
        cp_commit();

#pragma unroll
        for (int kt = 0; kt < kIntermediate / kExpertBK; ++kt) {
            const int stage = kt & 1;
            cp_wait<0>();
            __syncthreads();
            expand_q8_expert_tile(As, Cr, Sr, kt);
            __syncthreads();

            const int next = kt + 1;
            if (next < kIntermediate / kExpertBK) {
                stage_x(next & 1, next);
                stage_weight(next);
                cp_commit();
            }

            if (warp * 8 < cols) {
                unsigned af[2][4][4];
                unsigned bf[2][2];
                auto load_fragments = [&](int slot, int ki) {
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = mi * 16 + a_rowoff;
                        const int col = ki * 16 + a_coloff;
                        ldmatrix_x4(af[slot][mi][0], af[slot][mi][1], af[slot][mi][2],
                                    af[slot][mi][3],
                                    smem_addr(&As[row * kExpertBK + gemm_swz64(row, col)]));
                    }
                    const int brow = warp * 8 + b_rin;
                    const int bcol = ki * 16 + b_koff;
                    ldmatrix_x2(bf[slot][0], bf[slot][1],
                                smem_addr(&Bs[stage][brow * kExpertBK + gemm_swz64(brow, bcol)]));
                };
                load_fragments(0, 0);
#pragma unroll
                for (int ki = 0; ki < kExpertBK / 16; ++ki) {
                    const int slot = ki & 1;
                    if (ki + 1 < kExpertBK / 16) { load_fragments(slot ^ 1, ki + 1); }
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        mma_bf16(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3], af[slot][mi][0],
                                 af[slot][mi][1], af[slot][mi][2], af[slot][mi][3], bf[slot][0],
                                 bf[slot][1]);
                    }
                }
            }
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * 8 < cols) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int output_row0 = row0 + mi * 16 + gid;
                const int output_row1 = output_row0 + 8;
                const int col0        = begin + column_base + warp * 8 + 2 * lid;
                const int col1        = col0 + 1;
                const int local_col0  = warp * 8 + 2 * lid;
                const int local_col1  = local_col0 + 1;
                auto store            = [&](int col, int row, float value) {
                    if constexpr (Routed) {
                        grouped_output[static_cast<std::int64_t>(col) * kHidden + row] =
                            __float2bfloat16_rn(value);
                    } else {
                        const float merged =
                            __bfloat162float(
                                destination[static_cast<std::int64_t>(col) * kHidden + row]) +
                            routed_sum[static_cast<std::int64_t>(col) * kHidden + row] +
                            shared_scale[col] * value;
                        destination[static_cast<std::int64_t>(col) * kHidden + row] =
                            __float2bfloat16_rn(merged);
                    }
                };
                if (local_col0 < cols) {
                    store(col0, output_row0, acc[mi][0]);
                    store(col0, output_row1, acc[mi][2]);
                }
                if (local_col1 < cols) {
                    store(col1, output_row0, acc[mi][1]);
                    store(col1, output_row1, acc[mi][3]);
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// The NVFP4 route.
//
// The routed experts of this model are one contiguous weight plane, so the whole block runs on
// nvfp4_a4_mma_kernel (ops/linear/nvfp4/nvfp4_a4_mma.cuh) with four policies: which expert a tile
// serves (the scan's work list), which weight rows it stages, which activation columns it reads,
// and what the epilogue writes. Three things differ from the Q4/Q5 route beyond the codec:
//
//   * the chunk's activation plane is quantised once, up front, and both the routed and the
//     shared gate/up read it;
//   * the gate/up epilogue emits NVFP4 rather than bf16, so `down` needs no separate quantiser
//     and the intermediate plane is 288 bytes a row instead of 1024;
//   * the same kernels serve every token count this route is entered for, down to the one-token
//     ragged tail of a sliced call - decode itself runs elsewhere. They are launched over the
//     scan's work list, so a single token touches eight experts and reads eight experts'
//     weights -- the tile wastes compute on its empty columns, which decode does not pay for
//     because it is bound by the weight stream.
//
// The routed tile schedules are the ones the operator bench settled on: a 128-deep tile,
// because the 256-deep one takes 55 KiB of staging buffers and only one CTA then fits on an
// SM. The dense shared gate/up keeps the 256-deep tile, where one CTA is the right answer.
// ---------------------------------------------------------------------------------------------

using Nvfp4RoutedGateUpGeometry = Nvfp4Geometry<kExperts * 2 * kIntermediate, kHidden>;
using Nvfp4RoutedDownGeometry   = Nvfp4Geometry<kExperts * kHidden, kIntermediate>;
using Nvfp4SharedGateUpGeometry = Nvfp4Geometry<2 * kIntermediate, kHidden>;
using Nvfp4SharedDownGeometry   = Nvfp4Geometry<kHidden, kIntermediate>;

union alignas(16) SparseMoeBf16x8 {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

// Arch-neutral: every non-NVFP4 down codec's grouped route ends in this reduction, so it lives
// outside the NVFP4 guard below (its old home was inside, which hid it from the Ada build).
// Four 64-thread strips cover the 2048 output channels without
// sharing partial sums or changing a lane's rank-order accumulation.
constexpr int kReduceStrips  = 4;
constexpr int kReduceThreads = kHidden / (8 * kReduceStrips);
static_assert(kReduceThreads >= kTopK && kReduceThreads * kReduceStrips * 8 == kHidden);

template <bool Adaptive>
__global__ void sparse_moe_prefill_reduce_kernel(const __nv_bfloat16* __restrict__ grouped_output,
                                                 const int* __restrict__ packed_index,
                                                 const float* __restrict__ alpha,
                                                 float* __restrict__ routed_sum,
                                                 const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    // An adaptive call can be empty, so avoid multiplying those CTAs.
    constexpr int strips = Adaptive ? 1 : kReduceStrips;
    __shared__ int columns[kTopK];
    __shared__ float weights[kTopK];
    const int token = static_cast<int>(blockIdx.x) / strips;
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = (static_cast<int>(blockIdx.x) % strips) * kReduceThreads + tid;
    if (tid < kTopK) {
        columns[tid] = packed_index[token * kTopK + tid];
        weights[tid] = alpha[token * kTopK + tid];
    }
    __syncthreads();

    float values[8] = {};
#pragma unroll
    for (int route = 0; route < kTopK; ++route) {
        SparseMoeBf16x8 packed;
        packed.raw = load_vec<uint4>(
            grouped_output + static_cast<std::int64_t>(columns[route]) * kHidden + lane * 8);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 decoded = __bfloat1622float2(packed.pair[pair]);
            values[2 * pair] += weights[route] * decoded.x;
            values[2 * pair + 1] += weights[route] * decoded.y;
        }
    }
    // routed_sum aliases the 256-byte-aligned routed storage.
    auto* dst = routed_sum + static_cast<std::int64_t>(token) * kHidden + lane * 8;
    store_vec(dst, make_float4(values[0], values[1], values[2], values[3]));
    store_vec(dst + 4, make_float4(values[4], values[5], values[6], values[7]));
}

// 64 packets of 32 features per token group. Limit the
// redundant reads to four packets per SM and 32 tokens.
bool short_shared_down(int tokens, int sms) {
    return NINFERNO_BUILD_ARCH >= 80 && tokens <= 32 && 16 * ((tokens + 7) / 8) <= sms;
}

__global__ __launch_bounds__(32) void shared_down_fold(
    const __nv_bfloat16* __restrict__ input, int tokens, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ grouped,
    const int* __restrict__ packed, const float* __restrict__ alpha,
    const float* __restrict__ shared_scale, __nv_bfloat16* __restrict__ out) {
    // Each lane receives eight adjacent channels in shared
    // memory, then follows the original rank-ordered fold.
    const int row0 = blockIdx.x * 32;
    const int m = threadIdx.x / 4, p = threadIdx.x % 4, col = blockIdx.y * 8;
    float a[2][4] = {};
    q8_warp_pair<kIntermediate, 16, 1, 4>(input, tokens, codes, scales, row0, a);
    {
        __shared__ float accum[8][33];
#pragma unroll
        for (int q = 0; q < 2; ++q)
            for (int i = 0; i < 4; ++i) accum[2 * p + (i & 1)][16 * q + m + (i / 2) * 8] = a[q][i];
        __syncwarp();
        const int t = col + m;
        if (t >= tokens) return;
        const int channel = row0 + p * 8;
        float values[8]   = {};
#pragma unroll
        for (int j = 0; j < kTopK; j++) {
            const int pos      = t * kTopK + j;
            const float weight = alpha[pos];
            SparseMoeBf16x8 v;
            v.raw = load_vec<uint4>(grouped + packed[pos] * kHidden + channel);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 pair = __bfloat1622float2(v.pair[i]);
                values[2 * i] += weight * pair.x;
                values[2 * i + 1] += weight * pair.y;
            }
        }
        auto* dst = out + t * kHidden + channel;
        SparseMoeBf16x8 residual;
        residual.raw = load_vec<uint4>(dst);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto v       = __bfloat1622float2(residual.pair[i]);
            const auto* branch = &accum[m][p * 8 + 2 * i];
            residual.pair[i] =
                __floats2bfloat162_rn(v.x + values[2 * i] + shared_scale[t] * branch[0],
                                      v.y + values[2 * i + 1] + shared_scale[t] * branch[1]);
        }
        store_vec(dst, residual.raw);
    }
}
// The NVFP4 scan divides each expert's assignments into 64-column jobs.
// The short indexed path below may use a narrower tile only when all of an
// expert's assignments are guaranteed to fit that tile.
constexpr int kNvfp4JobColumns = 64;

#ifndef NINFERNO_WITHOUT_NVFP4  // NVFP4 expert banks: Blackwell-only schedule and kernel code

using Nvfp4RoutedSchedule = Nvfp4A4MmaSchedule<64, 128, 128, 2, 4, 2, 3>;
using Nvfp4DenseSchedule  = Nvfp4A4MmaSchedule<64, 128, 256, 4, 4, 2, 1>;

template <class Schedule>
struct Nvfp4ScheduleTag {
    using type = Schedule;
};

// The small-T shared-expert tiles below. The shared expert is dense, so its grid is the output rows
// over the tile width: at one token the schedules above leave 8 CTAs for gate/up and 16 for down,
// fewer than the SMs of any sm_120 board of the PCI-ID table (30 the fewest), and on the RTX 5090
// the pair measures 162 GB/s where the routed pair reaches 597. A narrower tile multiplies the CTA
// count without changing the bytes a CTA reads, and BlockM 16 stops staging 64 token rows when one
// exists. gate/up reaches 32 because `Nvfp4SharedGateUpRows` is not contiguous and stages scales
// per (row, k64); down stays at 64, the narrowest the contiguous scale path allows.
using Nvfp4SharedGateUpSmallTSchedule = Nvfp4A4MmaSchedule<16, 32, 128, 1, 4, 6, 4>;
// Four stages, not six: this geometry has 512 input rows over a 128-deep tile, so there are
// only four k-tiles to prefetch, and the extra two stages would buy nothing and cost 11.5 KiB
// of shared memory a block.
using Nvfp4SharedDownSmallTSchedule = Nvfp4A4MmaSchedule<16, 64, 128, 1, 2, 4, 4>;
// Below this many tokens the wide tile cannot fill the machine and the narrow one cannot lose.
constexpr int kNvfp4SharedSmallTokens = 32;

// The routed pair keeps BlockM at 64 because the work list is cut into column blocks of that
// width; only N narrows, which is what decides how many CTAs a job expands into.
using Nvfp4RoutedGateUpSmallTSchedule = Nvfp4A4MmaSchedule<64, 32, 128, 2, 2, 4, 1>;
using Nvfp4RoutedDownSmallTSchedule   = Nvfp4A4MmaSchedule<64, 64, 128, 2, 2, 2, 4>;
// Reached only by the ragged tail of a sliced call: this profile enters prefill at thirteen
// tokens, so a whole call never has two.
constexpr int kNvfp4RoutedSmallTokens = 2;

// The router's top eight are distinct. With at most T assignments per expert,
// the short gate/up tiles cover the whole job even on a concentrated route.
using Nvfp4CompactGate16 = Nvfp4A4MmaSchedule<16, 64, 128, 1, 4, 3, 4>;
using Nvfp4CompactGate32 = Nvfp4A4MmaSchedule<32, 64, 128, 2, 2, 3, 4>;
static_assert(Nvfp4CompactGate32::kBlockTokens == kCompactRouteTokens);
static_assert(kCompactRouteTokens <= kNvfp4JobColumns);

// One divisor per source matrix, taken from the row the value belongs to. The routed planes are
// stacks of separately quantised matrices - gate and up of an expert were quantised apart, so the
// stride is half an expert's gate/up rows - and a stack of one carries its reciprocal directly,
// which is what every plane did before there were stacks.
//
// This runs once per output element, so the index may not cost an integer division: `shift` is the
// stride's base-two logarithm where it has one, and every stride a source can give this
// architecture does.
struct Nvfp4SourceDivisorEpilogue {
    const float* __restrict__ divisors;
    float uniform;
    int divisor_rows;
    int shift;

    __device__ __forceinline__ float apply(std::int32_t row, std::int32_t, float value) const {
        if (divisors == nullptr) { return value * uniform; }
        const int index = shift >= 0 ? (row >> shift) : (row / divisor_rows);
        return value * __frcp_rn(divisors[index]);
    }
};

// A checkpoint's routed gate and up were quantized independently. Each
// branch spans 512 rows, down spans all 2048. A tile never crosses experts.
template <bool GateUp>
struct Nvfp4RoutedTileDivisor {
    const float* __restrict__ divisors;
    float first  = 0.0F;
    float second = 0.0F;

    template <class Jobs>
    __device__ __forceinline__ void bind(const Jobs& jobs) {
        const int e     = jobs.expert();
        const int index = GateUp ? 2 * e : e;
        first           = __frcp_rn(divisors[index]);
        if constexpr (GateUp) { second = __frcp_rn(divisors[index + 1]); }
    }

    __device__ __forceinline__ float apply(std::int32_t row, std::int32_t, float value) const {
        static_assert((kIntermediate & (kIntermediate - 1)) == 0);
        const float factor = GateUp && (row & kIntermediate) ? second : first;
        return value * factor;
    }
};

// A stacked plane reads its divisors per row; a plane with one carries its reciprocal and never
// touches the plane of them.
Nvfp4SourceDivisorEpilogue nvfp4_divisor_epilogue(const Weight& weight) {
    const int rows = weight.weight_divisor_rows;
    if (rows == weight.n) { return {nullptr, 1.0F / weight.weight_scale_divisor, rows, -1}; }
    const int shift =
        (rows > 0 && (rows & (rows - 1)) == 0) ? std::countr_zero(static_cast<unsigned>(rows)) : -1;
    return {static_cast<const float*>(weight.weight_divisors), 0.0F, rows, shift};
}

// The scan emits one job per column tile of this width, so it has to match the tile the routed
// schedules stage.
static_assert(Nvfp4RoutedSchedule::kBlockTokens == 64);
static_assert(Nvfp4RoutedGateUpSmallTSchedule::kBlockTokens == kNvfp4JobColumns);
static_assert(Nvfp4RoutedDownSmallTSchedule::kBlockTokens == kNvfp4JobColumns);

// The routed grid is sized from a host-side bound on the work list; the real count lives on the
// device, so tiles past the end leave before they touch a weight plane.
struct Nvfp4Jobs {
    const int* __restrict__ experts;
    const int* __restrict__ columns;
    const int* __restrict__ count;

    __device__ __forceinline__ int expert() const { return experts[blockIdx.y]; }

    __device__ __forceinline__ int column_base() const { return columns[blockIdx.y]; }

    __device__ __forceinline__ bool live() const { return static_cast<int>(blockIdx.y) < count[0]; }

    __device__ __forceinline__ int begin(const int* offsets) const { return offsets[expert()]; }

    __device__ __forceinline__ int size(const int* offsets) const {
        const int e = expert();
        return offsets[e + 1] - offsets[e];
    }
};

// A compact record is always initialized, even past the live count. Those
// sentinel records have zero size, so neither source lookup runs for them.
struct Nvfp4CompactJobs {
    const int* __restrict__ records;

    int cached      = 0;
    int code_token  = 0;
    int scale_token = 0;

    __device__ __forceinline__ int gather(int column) const {
        return column == static_cast<int>(threadIdx.x) ? scale_token : code_token;
    }

    template <class Schedule, class Tokens, class Output, class Rows>
    __device__ __forceinline__ void bind(Tokens& tokens, Output& output, Rows& rows) {
        cached = records[blockIdx.y];
        if constexpr (requires { tokens.packed_token; }) {
            // One source for codes, one for scales; both stay put over K.
            static_assert(Schedule::kBlockTokens * Schedule::kSegmentsPerRow <= Schedule::kThreads);
            static_assert(Schedule::kK64PerStage <= 4);
            const int c    = static_cast<int>(threadIdx.x) / Schedule::kSegmentsPerRow;
            const int s    = static_cast<int>(threadIdx.x);
            const int n    = size(nullptr);
            const int base = begin(nullptr);
            code_token     = c < n ? tokens.packed_token[base + c] : 0;
            scale_token    = s < n ? tokens.packed_token[base + s] : 0;
        }
        tokens.jobs = *this;
        output.jobs = *this;
        if constexpr (requires { rows.jobs; }) { rows.jobs = *this; }
    }

    __device__ __forceinline__ int record() const { return cached; }

    __device__ __forceinline__ int expert() const { return record() & 255; }

    __device__ __forceinline__ int column_base() const { return 0; }

    __device__ __forceinline__ bool live() const { return record() != 0; }

    __device__ __forceinline__ int begin(const int*) const { return (record() >> 8) & 255; }

    __device__ __forceinline__ int size(const int*) const { return record() >> 16; }
};

template <int BlockM, class Jobs>
struct Nvfp4RoutedRaster {
    Jobs jobs;

    __device__ __forceinline__ void blocks(int& block_row, int& block_token) const {
        block_row   = static_cast<int>(blockIdx.x);
        block_token = jobs.column_base() / BlockM;
    }

    __device__ __forceinline__ bool live() const { return jobs.live(); }
};

// `down` weight rows are contiguous inside an expert, so folding the expert's row base into the
// block row lets the stock identity row policy and the stock contiguous scale staging address
// the plane without knowing about routing.
template <int BlockM, int BlockN, class Jobs>
struct Nvfp4RoutedDownRaster {
    Jobs jobs;

    __device__ __forceinline__ void blocks(int& block_row, int& block_token) const {
        block_row   = jobs.expert() * (kHidden / BlockN) + static_cast<int>(blockIdx.x);
        block_token = jobs.column_base() / BlockM;
    }

    __device__ __forceinline__ bool live() const { return jobs.live(); }
};

template <int RowsPerBranch, class Jobs>
struct Nvfp4ExpertGateUpRows {
    static constexpr bool kContiguous   = false;
    static constexpr bool kPaired       = true;
    static constexpr int kRowsPerBranch = RowsPerBranch;

    Jobs jobs;

    __device__ __forceinline__ int weight_row(int row_begin, int local_row, int) const {
        const int within = row_begin + (local_row & (kRowsPerBranch - 1)) +
                           (local_row >= kRowsPerBranch ? kIntermediate : 0);
        return jobs.expert() * (2 * kIntermediate) + within;
    }
};

// The chunk's activation plane is shared by every expert; the route decides which rows this
// expert reads and how many there are.
template <class Jobs>
struct Nvfp4RoutedGatherTokens {
    const int* __restrict__ packed_token;
    const int* __restrict__ expert_offsets;
    Jobs jobs;

    __device__ __forceinline__ int source_token(int column) const {
        if constexpr (requires { jobs.gather(column); }) {
            return jobs.gather(column);
        } else {
            return packed_token[jobs.begin(expert_offsets) + column];
        }
    }

    __device__ __forceinline__ int active_tokens(int) const { return jobs.size(expert_offsets); }
};

// `down` reads what gate/up wrote, which is already in route order, so this is an offset rather
// than a lookup.
template <class Jobs>
struct Nvfp4RoutedPackedTokens {
    const int* __restrict__ expert_offsets;
    Jobs jobs;

    __device__ __forceinline__ int source_token(int column) const {
        return jobs.begin(expert_offsets) + column;
    }

    __device__ __forceinline__ int active_tokens(int) const { return jobs.size(expert_offsets); }
};

union Nvfp4Bf16Pair {
    unsigned bits;
    __nv_bfloat162 values;
};

__device__ __forceinline__ unsigned nvfp4_swiglu_pair(unsigned gate_bits, unsigned up_bits) {
    Nvfp4Bf16Pair gate{gate_bits};
    Nvfp4Bf16Pair up{up_bits};
    const float2 g = __bfloat1622float2(gate.values);
    const float2 u = __bfloat1622float2(up.values);
    Nvfp4Bf16Pair result;
    result.values = __floats2bfloat162_rn(silu(g.x) * u.x, silu(g.y) * u.y);
    return result.bits;
}

// One store is half an NVFP4 group, so every thread of the block takes part instead of half of
// them; the group's maximum is completed across the neighbouring lane. The two lanes of a pair
// always share a token, so they are active together.
__device__ __forceinline__ void nvfp4_store_half_group(std::uint8_t* codes, std::uint8_t* scales,
                                                       std::int64_t row_stride_codes,
                                                       std::int64_t row_stride_scales,
                                                       std::int64_t packed, std::int32_t row,
                                                       uint4 gate, uint4 up, float divisor) {
    const std::uint32_t bits[4] = {
        nvfp4_swiglu_pair(gate.x, up.x),
        nvfp4_swiglu_pair(gate.y, up.y),
        nvfp4_swiglu_pair(gate.z, up.z),
        nvfp4_swiglu_pair(gate.w, up.w),
    };
    float2 values[4];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        values[pair] = bf16x2_bits_to_float2(bits[pair]);
        max_abs      = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs      = fmaxf(max_abs, fabsf(values[pair].y));
    }
    // The two lanes of a group are always both here or both gone, because they share a token, so
    // the mask is known and does not have to be asked for. `__activemask` is not composable with a
    // shuffle: if the compiler reconverges differently it can name a lane that has left.
    const unsigned pair_mask = 3U << (threadIdx.x & 31U & ~1U);
    max_abs                  = fmaxf(max_abs, __shfl_xor_sync(pair_mask, max_abs, 1));

    const float scale_unencoded = __fdiv_rn(divisor * max_abs, 6.0F);
    const std::uint8_t scale    = __nv_cvt_float_to_fp8(scale_unencoded, __NV_SATFINITE, __NV_E4M3);
    std::uint32_t word          = 0;
    if (scale != 0) {
        const float reciprocal = __frcp_rn(decode_nvfp4_e4m3(scale));
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            values[pair].x = values[pair].x * divisor * reciprocal;
            values[pair].y = values[pair].y * divisor * reciprocal;
        }
        word = pack_nvfp4_e2m1x8(values);
    }
    const int half      = (row >> 3) & 1;
    const int group_row = row & ~15;
    store_vec(codes + packed * row_stride_codes + (group_row >> 1) + half * 4, word);
    if (half == 0) { scales[packed * row_stride_scales + (group_row >> 4)] = scale; }
}

template <class Jobs>
struct Nvfp4RoutedGateUpOutput {
    std::uint8_t* codes;
    std::uint8_t* scales;
    const int* __restrict__ expert_offsets;
    Jobs jobs;
    float divisor;

    __device__ __forceinline__ void store_pair_vector(std::int32_t row, std::int32_t column,
                                                      uint4 gate, uint4 up) const {
        const std::int64_t packed = jobs.begin(expert_offsets) + column;
        nvfp4_store_half_group(codes, scales, kIntermediate / 2, kIntermediate / 16, packed, row,
                               gate, up, divisor);
    }
};

template <class Jobs>
struct Nvfp4RoutedDownOutput {
    __nv_bfloat16* data;
    const int* __restrict__ expert_offsets;
    Jobs jobs;

    __device__ __forceinline__ void store_vector(std::int32_t row, std::int32_t column,
                                                 uint4 values) const {
        const std::int64_t packed = jobs.begin(expert_offsets) + column;
        store_vec(data + packed * kHidden + (row & (kHidden - 1)), values);
    }
};

template <int RowsPerBranch>
struct Nvfp4SharedGateUpRows {
    static constexpr bool kContiguous   = false;
    static constexpr bool kPaired       = true;
    static constexpr int kRowsPerBranch = RowsPerBranch;

    __device__ __forceinline__ int weight_row(int row_begin, int local_row, int) const {
        return row_begin + (local_row & (kRowsPerBranch - 1)) +
               (local_row >= kRowsPerBranch ? kIntermediate : 0);
    }
};

struct Nvfp4SharedGateUpOutput {
    std::uint8_t* codes;
    std::uint8_t* scales;
    float divisor;

    __device__ __forceinline__ void store_pair_vector(std::int32_t row, std::int32_t column,
                                                      uint4 gate, uint4 up) const {
        nvfp4_store_half_group(codes, scales, kIntermediate / 2, kIntermediate / 16, column, row,
                               gate, up, divisor);
    }
};

// The block's last write: the residual it was handed, plus the routed sum the reduce kernel
// built, plus the shared expert scaled by its gate.
struct Nvfp4SharedDownOutput {
    __nv_bfloat16* destination;
    const __nv_bfloat16* __restrict__ grouped_output;
    const int* __restrict__ packed_index;
    const float* __restrict__ alpha;
    const float* __restrict__ shared_scale;

    // The routed sum is formed here rather than by a kernel of its own. This epilogue already
    // visits every (token, hidden) element once and already had to read the sum back, so reading
    // the eight expert rows instead costs the same traffic and saves a graph node per layer.
    __device__ __forceinline__ void store_vector(std::int32_t row, std::int32_t column,
                                                 uint4 values) const {
        const std::int64_t base = static_cast<std::int64_t>(column) * kHidden + row;
        const float gain        = shared_scale[column];
        float routed[8]         = {};
#pragma unroll
        for (int route = 0; route < kTopK; ++route) {
            const int packed   = packed_index[column * kTopK + route];
            const float weight = alpha[column * kTopK + route];
            const uint4 raw =
                load_vec<uint4>(grouped_output + static_cast<std::int64_t>(packed) * kHidden + row);
            const std::uint32_t words[4]{raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int index = 0; index < 4; ++index) {
                const Nvfp4Bf16Pair slot{words[index]};
                const float2 decoded = __bfloat1622float2(slot.values);
                routed[2 * index] += weight * decoded.x;
                routed[2 * index + 1] += weight * decoded.y;
            }
        }
        const Nvfp4Bf16Pair pair[4] = {{values.x}, {values.y}, {values.z}, {values.w}};
#pragma unroll
        for (int index = 0; index < 4; ++index) {
            const float2 shared   = __bfloat1622float2(pair[index].values);
            const std::int64_t at = base + 2 * index;
            destination[at]       = __float2bfloat16_rn(__bfloat162float(destination[at]) +
                                                        routed[2 * index] + gain * shared.x);
            destination[at + 1]   = __float2bfloat16_rn(__bfloat162float(destination[at + 1]) +
                                                        routed[2 * index + 1] + gain * shared.y);
        }
    }
};

struct Nvfp4PrefillPlanes {
    std::uint8_t* input_codes;
    std::uint8_t* input_scales;
    std::uint8_t* routed_codes;
    std::uint8_t* routed_scales;
    std::uint8_t* shared_codes;
    std::uint8_t* shared_scales;
};

void launch_sparse_moe_prefill_nvfp4(const __nv_bfloat16* input, const SparseMoeWeights& weights,
                                     __nv_bfloat16* destination, int tokens, int assignments,
                                     int max_route_jobs, const int* packed_token,
                                     const int* offsets, const int* route_job_experts,
                                     const int* route_job_columns, const int* route_job_count,
                                     const int* packed_index, const float* alpha,
                                     const float* shared_scale, __nv_bfloat16* grouped_io,
                                     float* /*routed_sum*/, Nvfp4PrefillPlanes planes,
                                     const int* compact_jobs, cudaStream_t stream) {
    const Nvfp4Jobs index_jobs{route_job_experts, route_job_columns, route_job_count};
    const Nvfp4CompactJobs short_jobs{compact_jobs};

    // One quantisation of the chunk serves both the routed and the shared gate/up. Below the
    // small-token threshold the router has already produced it on its way out, except under
    // --activations exact, where every width takes the MMA router.
    if (tokens > kRouterSimtMaxTokens || invariant_routes_active()) {
        launch_nvfp4_a4_quantize(input, kHidden, kHidden, tokens,
                                 weights.routed_gate_up.input_scale_divisor,
                                 {planes.input_codes, planes.input_scales,
                                  static_cast<std::size_t>(tokens) * (kHidden / 16)},
                                 Nvfp4ScaleLayout::RowMajor, stream);
    }

    const Nvfp4A4Plane chunk{planes.input_codes, planes.input_scales};
    const Nvfp4A4Plane routed_middle{planes.routed_codes, planes.routed_scales};
    const Nvfp4A4Plane shared_middle{planes.shared_codes, planes.shared_scales};

    {
        // Alpha keeps only what the whole plane shares; the row's own divisor is the epilogue's.
        const float scale = 1.0F / weights.routed_gate_up.input_scale_divisor;
        const Nvfp4SourceDivisorEpilogue epilogue = nvfp4_divisor_epilogue(weights.routed_gate_up);
        const auto launch = [&](auto tag, auto jobs, int grid_jobs, auto tile_epilogue) {
            using Jobs = decltype(jobs);
            const Nvfp4RoutedGatherTokens<Jobs> token_policy{packed_token, offsets, jobs};
            const Nvfp4RoutedGateUpOutput<Jobs> output{planes.routed_codes, planes.routed_scales,
                                                       offsets, jobs,
                                                       weights.routed_down.input_scale_divisor};
            using Schedule          = typename decltype(tag)::type;
            constexpr int kPairRows = Schedule::kBlockRows / 2;
            using Rows              = Nvfp4ExpertGateUpRows<kPairRows, Jobs>;
            using Raster            = Nvfp4RoutedRaster<Schedule::kBlockTokens, Jobs>;
            const dim3 grid(kIntermediate / kPairRows, grid_jobs);
            launch_nvfp4_a4_mma_geometry<Schedule, Nvfp4RoutedGateUpGeometry>(
                grid, chunk, static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata),
                static_cast<const std::uint8_t*>(weights.routed_gate_up.scales), assignments, scale,
                tile_epilogue, output, Rows{jobs}, token_policy, Raster{jobs}, stream);
        };
        if (compact_jobs) {
            const Nvfp4RoutedTileDivisor<true> tile{epilogue.divisors};
            if (tokens <= Nvfp4CompactGate16::kBlockTokens) {
                launch(Nvfp4ScheduleTag<Nvfp4CompactGate16>{}, short_jobs, assignments, tile);
            } else {
                launch(Nvfp4ScheduleTag<Nvfp4CompactGate32>{}, short_jobs, assignments, tile);
            }
        } else if (tokens <= kNvfp4RoutedSmallTokens) {
            launch(Nvfp4ScheduleTag<Nvfp4RoutedGateUpSmallTSchedule>{}, index_jobs, max_route_jobs,
                   epilogue);
        } else {
            launch(Nvfp4ScheduleTag<Nvfp4RoutedSchedule>{}, index_jobs, max_route_jobs, epilogue);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    {
        const float scale                         = 1.0F / weights.routed_down.input_scale_divisor;
        const Nvfp4SourceDivisorEpilogue epilogue = nvfp4_divisor_epilogue(weights.routed_down);
        const auto launch = [&](auto tag, auto jobs, int grid_jobs, auto tile_epilogue) {
            using Jobs = decltype(jobs);
            const Nvfp4RoutedPackedTokens<Jobs> token_policy{offsets, jobs};
            const Nvfp4RoutedDownOutput<Jobs> output{grouped_io, offsets, jobs};
            using Schedule = typename decltype(tag)::type;
            using Raster =
                Nvfp4RoutedDownRaster<Schedule::kBlockTokens, Schedule::kBlockRows, Jobs>;
            const dim3 grid(kHidden / Schedule::kBlockRows, grid_jobs);
            launch_nvfp4_a4_mma_geometry<Schedule, Nvfp4RoutedDownGeometry>(
                grid, routed_middle, static_cast<const std::uint8_t*>(weights.routed_down.qdata),
                static_cast<const std::uint8_t*>(weights.routed_down.scales), assignments, scale,
                tile_epilogue, output, Nvfp4IdentityRows{}, token_policy, Raster{jobs}, stream);
        };
        if (compact_jobs) {
            launch(Nvfp4ScheduleTag<Nvfp4RoutedSchedule>{}, short_jobs, assignments,
                   Nvfp4RoutedTileDivisor<false>{epilogue.divisors});
        } else if (tokens <= kNvfp4RoutedSmallTokens) {
            launch(Nvfp4ScheduleTag<Nvfp4RoutedDownSmallTSchedule>{}, index_jobs, max_route_jobs,
                   epilogue);
        } else {
            launch(Nvfp4ScheduleTag<Nvfp4RoutedSchedule>{}, index_jobs, max_route_jobs, epilogue);
        }
        CUDA_CHECK(cudaGetLastError());
    }


    {
        const float scale = 1.0F / weights.shared_gate_up.input_scale_divisor;
        const Nvfp4SourceDivisorEpilogue epilogue = nvfp4_divisor_epilogue(weights.shared_gate_up);
        const Nvfp4SharedGateUpOutput output{planes.shared_codes, planes.shared_scales,
                                             weights.shared_down.input_scale_divisor};
        const auto launch = [&](auto tag) {
            using Schedule          = typename decltype(tag)::type;
            constexpr int kPairRows = Schedule::kBlockRows / 2;
            using Rows              = Nvfp4SharedGateUpRows<kPairRows>;
            const dim3 grid(kIntermediate / kPairRows,
                            (tokens + Schedule::kBlockTokens - 1) / Schedule::kBlockTokens);
            launch_nvfp4_a4_mma_geometry<Schedule, Nvfp4SharedGateUpGeometry>(
                grid, chunk, static_cast<const std::uint8_t*>(weights.shared_gate_up.qdata),
                static_cast<const std::uint8_t*>(weights.shared_gate_up.scales), tokens, scale,
                epilogue, output, Rows{}, Nvfp4A4IdentityTokens{}, Nvfp4A4GridRaster{}, stream);
        };
        if (tokens < kNvfp4SharedSmallTokens) {
            launch(Nvfp4ScheduleTag<Nvfp4SharedGateUpSmallTSchedule>{});
        } else {
            launch(Nvfp4ScheduleTag<Nvfp4DenseSchedule>{});
        }
        CUDA_CHECK(cudaGetLastError());
    }

    {
        const float scale                         = 1.0F / weights.shared_down.input_scale_divisor;
        const Nvfp4SourceDivisorEpilogue epilogue = nvfp4_divisor_epilogue(weights.shared_down);
        const Nvfp4SharedDownOutput output{destination, grouped_io, packed_index, alpha,
                                           shared_scale};
        const auto launch = [&](auto tag) {
            using Schedule = typename decltype(tag)::type;
            const dim3 grid(kHidden / Schedule::kBlockRows,
                            (tokens + Schedule::kBlockTokens - 1) / Schedule::kBlockTokens);
            launch_nvfp4_a4_mma_geometry<Schedule, Nvfp4SharedDownGeometry>(
                grid, shared_middle, static_cast<const std::uint8_t*>(weights.shared_down.qdata),
                static_cast<const std::uint8_t*>(weights.shared_down.scales), tokens, scale,
                epilogue, output, Nvfp4IdentityRows{}, Nvfp4A4IdentityTokens{}, Nvfp4A4GridRaster{},
                stream);
        };
        if (tokens < kNvfp4SharedSmallTokens) {
            launch(Nvfp4ScheduleTag<Nvfp4SharedDownSmallTSchedule>{});
        } else {
            launch(Nvfp4ScheduleTag<Nvfp4RoutedSchedule>{});
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

#endif

} // namespace

// FUSION-SITE: sparse_moe_prefill_route
void sparse_moe_prefill_launch(const Tensor& x, const SparseMoeWeights& weights,
                               Tensor& destination, const SparseMoePrefillPlan& plan,
                               const SparseMoePrefillWorkspace& workspace,
                               DeviceExecutionView execution) {
    if (x.ne[1] != plan.tokens || destination.ne[1] != plan.tokens || plan.slice_tokens < 1) {
        throw std::invalid_argument("sparse_moe prefill: launch plan does not match tensors");
    }
    const cudaStream_t stream = execution.stream;

    const auto* router = static_cast<const __nv_bfloat16*>(weights.router_shared_gate.qdata);
    const auto* routed_gate_codes = static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata);
    const auto* routed_gate_scales =
        static_cast<const std::uint8_t*>(weights.routed_gate_up.scales);
    const auto* routed_down_codes  = static_cast<const std::uint8_t*>(weights.routed_down.qdata);
    const auto* routed_down_high   = static_cast<const std::uint8_t*>(weights.routed_down.qhigh);
    const auto* routed_down_scales = static_cast<const std::uint8_t*>(weights.routed_down.scales);
    const auto* shared_gate_codes  = static_cast<const std::uint8_t*>(weights.shared_gate_up.qdata);
    const auto* shared_gate_scales =
        static_cast<const std::uint8_t*>(weights.shared_gate_up.scales);
    const auto* shared_down_codes  = static_cast<const std::uint8_t*>(weights.shared_down.qdata);
    const auto* shared_down_scales = static_cast<const std::uint8_t*>(weights.shared_down.scales);

    auto* ids               = static_cast<int*>(workspace.token_ids.data);
    auto* alpha             = static_cast<float*>(workspace.token_alpha.data);
    auto* local_rank        = static_cast<int*>(workspace.local_rank.data);
    auto* packed_index      = static_cast<int*>(workspace.packed_index.data);
    auto* shared_scale      = static_cast<float*>(workspace.shared_scale.data);
    auto* tile_counts       = static_cast<int*>(workspace.tile_counts.data);
    auto* tile_bases        = static_cast<int*>(workspace.tile_bases.data);
    auto* offsets           = static_cast<int*>(workspace.expert_offsets.data);
    auto* route_job_experts = static_cast<int*>(workspace.route_job_experts.data);
    auto* route_job_columns = static_cast<int*>(workspace.route_job_columns.data);
    auto* route_job_count   = static_cast<int*>(workspace.route_job_count.data);
    auto* scores            = static_cast<float*>(workspace.score_storage.data);
    auto* shared_activation = static_cast<__nv_bfloat16*>(workspace.shared_activation.data);
    auto* grouped_io        = static_cast<__nv_bfloat16*>(workspace.grouped_io.data);
    auto* packed_token      = static_cast<int*>(workspace.packed_token.data);
    auto* routed_activation = static_cast<__nv_bfloat16*>(workspace.routed_storage.data);
    auto* routed_sum        = static_cast<float*>(workspace.routed_sum.data);

    for (std::int32_t token0 = 0; token0 < plan.tokens; token0 += plan.slice_tokens) {
        const std::int32_t tokens =
            std::min(plan.slice_tokens, static_cast<std::int32_t>(plan.tokens - token0));
        const Tensor input_slice = x.slice(1, token0, tokens);
        Tensor output_slice      = destination.slice(1, token0, tokens);
        const auto* input        = static_cast<const __nv_bfloat16*>(input_slice.data);
        auto* output             = static_cast<__nv_bfloat16*>(output_slice.data);
        const int route_tiles =
            (tokens + kSparseMoeRouteTileTokens - 1) / kSparseMoeRouteTileTokens;
        const int assignments   = tokens * kTopK;
#ifdef NINFERNO_WITHOUT_NVFP4
        if (weights.routed_gate_up.qtype == QType::NVFP4) {
            throw std::logic_error("sparse_moe prefill: NVFP4 banks are not built for this arch");
        }
        const bool nvfp4        = false;
#else
        const bool nvfp4        = weights.routed_gate_up.qtype == QType::NVFP4;
#endif
        const int adaptive_last = weights.routed_down.qtype == QType::Q5_G64_FP16   ? 51
                                  : weights.routed_down.qtype == QType::Q6_G64_FP16 ? 52
                                                                                    : 0;
        // The token-oriented adaptive route (the decode kernels, picked on the device when the
        // routing is spread thin) rounds differently from the grouped route, and whether it is
        // picked depends on the other tokens of the call. A prefill token's bytes must not, nor
        // any token's under --activations exact (a decode or verify batch of 47..52 tokens
        // reaches here too), so under either profile every call takes the grouped route.
        const bool adaptive = !nvfp4 && !prefill_routes_active() && !invariant_routes_active() &&
                              tokens >= 47 && tokens <= adaptive_last;

        // Only this profile: the small-token router folds the NVFP4 quantisation of the chunk
        // into the same launch, and its reduction order differs from the MMA router's, so a
        // groupwise call would change scores for nothing. Under --activations exact a token's
        // scores must not follow the call's width: the MMA router at every width.
        if (nvfp4 && tokens <= kRouterSimtMaxTokens && !invariant_routes_active()) {
            const auto launch = [&]<int Tile>() {
                constexpr int encoder_blocks = Tile * (kHidden / 16) / kRouterSimtThreads;
                const dim3 grid((tokens + Tile - 1) / Tile, (kRouterRows + 1) / 2 + encoder_blocks);
                sparse_moe_prefill_router_simt_kernel<Tile>
                    <<<grid, kRouterSimtThreads, 0, stream>>>(
                        input, router, scores, tokens,
                        static_cast<std::uint8_t*>(workspace.nvfp4_input_codes.data),
                        static_cast<std::uint8_t*>(workspace.nvfp4_input_scales.data),
                        weights.routed_gate_up.input_scale_divisor);
            };
            // Two six-column tiles avoid a third weight pass. Four columns
            // otherwise expose more independent work at the same pass count
            // or allow the higher residency of the smaller register tile.
            if ((tokens + 3) / 4 == 3)
                launch.template operator()<6>();
            else
                launch.template operator()<4>();
        } else {
            if (packet_grid(tokens, execution.multiprocessor_count)) {
                packet_router<<<dim3(kRouterBlocks, (tokens + 7) / 8), 32, 0, stream>>>(
                    input, router, scores, tokens);
            } else if (narrow_router(tokens, execution.multiprocessor_count)) {
                const dim3 grid(kRouterBlocks, (tokens + kRouterNarrow - 1) / kRouterNarrow);
                sparse_moe_prefill_router_mma_kernel<kRouterBM, kRouterNarrow, 256>
                    <<<grid, kRouterNarrow * 4, 0, stream>>>(input, router, scores, tokens);
            } else {
                const auto launch = [&]<int BM>() {
                    const dim3 grid((kRouterRows + BM - 1) / BM,
                                    (tokens + kRouterBN - 1) / kRouterBN);
                    sparse_moe_prefill_router_mma_kernel<BM, kRouterBN, kRouterBK>
                        <<<grid, kRouterThreads, 0, stream>>>(input, router, scores, tokens);
                };
                if (wide_router(tokens, execution.multiprocessor_count))
                    launch.template operator()<kRouterWideBM>();
                else
                    launch.template operator()<kRouterBM>();
            }
        }
        CUDA_CHECK(cudaGetLastError());

        const bool routed_gate_up_q4 = weights.routed_gate_up.qtype == QType::Q4_G64_FP16;
        // Like the Q4 route, NVFP4 stages its activation tile from the chunk through the route
        // order, so it needs the packed token map rather than a materialised gather.
        const bool needs_packed_token = routed_gate_up_q4 || nvfp4;
        // One warp per token can carry up to two route tiles. A Q4 slice
        // tail and the invariant profile may reach this at any width.
        // Q8 still gathers activations. Its gather computes the same packed
        // indices from the tile bases and ranks, after their publication.
        constexpr int mask_tiles = 2;
        static_assert(mask_tiles * kSparseMoeRouteTileTokens <= 32 &&
                      mask_tiles * kSparseMoeRouteTileTokens <= kNvfp4JobColumns);
        const bool fused_route =
            NINFERNO_BUILD_ARCH >= 80 && !adaptive && route_tiles <= mask_tiles;
        // The compact epilogues expect one source divisor per branch. Other
        // strides, a single route tile and long routes keep their original
        // work lists and generic divisor addressing.
        const bool compact = nvfp4 && route_tiles > 1 && tokens <= kCompactRouteTokens &&
                             weights.routed_gate_up.weight_divisors != nullptr &&
                             weights.routed_gate_up.weight_divisor_rows == kIntermediate &&
                             weights.routed_down.weight_divisors != nullptr &&
                             weights.routed_down.weight_divisor_rows == kHidden;
        if (fused_route) {
            const auto launch = [&]<int Warps>() {
                sparse_moe_prefill_small_route_kernel<Warps><<<1, Warps * 32, 0, stream>>>(
                    scores, ids, alpha, shared_scale, local_rank, tile_counts, tile_bases, offsets,
                    route_job_experts, route_job_columns, route_job_count, packed_index,
                    packed_token, tokens, compact);
            };
            if (route_tiles == 1) {
                launch.template operator()<kSparseMoeRouteTileTokens>();
            } else {
                launch.template operator()<mask_tiles * kSparseMoeRouteTileTokens>();
            }
        } else {
            sparse_moe_prefill_select_count_kernel<<<route_tiles, kRouterThreads, 0, stream>>>(
                scores, ids, alpha, shared_scale, local_rank, tile_counts, tokens);
        }
        CUDA_CHECK(cudaGetLastError());

        const bool wide_plan = tokens >= kSparseMoePrefillWideMin;
        // The NVFP4 tile is 64 columns wide at every token count, so its jobs have to be too.
        const int route_job_bn = nvfp4 ? kNvfp4JobColumns : (wide_plan ? 64 : 32);
        // The scan emits one route job per nonempty column tile of an expert, so it cannot
        // emit more than one job per full tile of assignments plus one tail per expert --
        // the same bound the workspace is sized by. Each job expands into row blocks, and
        // sizing the grid from that product keeps a persistent block on one work item while
        // there are fewer work items than the cap, instead of a fixed count that has to
        // iterate. The exact job count only exists on the device.
        // A routed token reaches one expert per assignment, so the tail term is bounded by the
        // assignment count as well as by the expert count. Narrowing it launches fewer blocks that
        // would exit at once; it is numerically inert, and it is applied only here because on the
        // groupwise routes it was measured at zero and is not this change's to make.
        const int max_route_jobs =
            assignments / route_job_bn + (nvfp4 ? std::min(kExperts, assignments) : kExperts);
        const int routed_gate_work   = max_route_jobs * (kIntermediate / (kExpertBM / 2));
        const int routed_down_work   = max_route_jobs * (kHidden / kExpertBM);
        const int routed_gate_blocks = std::min(routed_gate_work, kPrefillMaxBlocks);
        const int routed_down_blocks = std::min(routed_down_work, kPrefillMaxBlocks);
        const bool index_in_scan =
            needs_packed_token && !adaptive && !fused_route && route_tiles <= kIndexedRouteTiles;
        // Long indexed routes leave both maps in the dead count
        // plane. Read all tile counts before the second launch.
        const bool tiled_index = needs_packed_token && !adaptive && route_tiles > 16;
        if (tiled_index) {
            const auto scan = [&]<int Rows>() {
                sparse_tile_totals<Rows>
                    <<<kExperts / kRouteColumns, kRouteColumns * 32, 0, stream>>>(
                        tile_counts, tile_bases, route_tiles);
            };
            if (route_tiles <= 32)
                scan.template operator()<1>();
            else if (route_tiles <= 64)
                scan.template operator()<2>();
            else if (route_tiles <= 128)
                scan.template operator()<4>();
            else if (route_tiles <= 256)
                scan.template operator()<8>();
            else
                scan.template operator()<16>();
        } else if (index_in_scan) {
            // The number of tiles and job width are graph constants.
            // Avoid a dynamic division and masked count loads in this CTA.
            static_assert(kNvfp4JobColumns == 64 && kIndexedRouteTiles == 8);
            const auto launch = [&]<int Tiles>() {
                // The mask route above has the first tiles from sm_80 on.
                if constexpr (NINFERNO_BUILD_ARCH < 80 || Tiles > mask_tiles) {
                    const auto run = [&]<bool Multi>() {
                        sparse_moe_scan_index_kernel<Tiles, Multi>
                            <<<1, kExpertThreads, 0, stream>>>(
                                tile_counts, tile_bases, offsets, route_job_experts,
                                route_job_columns, route_job_count, tokens, ids, local_rank,
                                packed_index, packed_token, compact);
                    };
                    if constexpr (Tiles * kSparseMoeRouteTileTokens > 32) {
                        if (route_job_bn == 32) return run.template operator()<true>();
                    }
                    run.template operator()<false>();
                }
            };
            switch (route_tiles) {
            case 1:
                launch.template operator()<1>();
                break;
            case 2:
                launch.template operator()<2>();
                break;
            case 3:
                launch.template operator()<3>();
                break;
            case 4:
                launch.template operator()<4>();
                break;
            case 5:
                launch.template operator()<5>();
                break;
            case 6:
                launch.template operator()<6>();
                break;
            case 7:
                launch.template operator()<7>();
                break;
            case 8:
                launch.template operator()<8>();
                break;
            }
        } else if (!fused_route) {
            // One, two or four contiguous partitions of the tile history.
            // Unit-stride loads per expert row at every partition count.
            const int segments     = route_tiles <= 16 ? 1 : route_tiles <= 64 ? 2 : 4;
            const auto scan_kernel = segments == 1   ? sparse_moe_prefill_scan_kernel<1>
                                     : segments == 2 ? sparse_moe_prefill_scan_kernel<2>
                                                     : sparse_moe_prefill_scan_kernel<4>;
            scan_kernel<<<1, segments * kExpertThreads, 0, stream>>>(
                tile_counts, tile_bases, offsets, route_job_experts, route_job_columns,
                route_job_count, route_tiles, route_job_bn, tokens, adaptive);
        }
        CUDA_CHECK(cudaGetLastError());

        const int index_blocks = (assignments + kExpertThreads - 1) / kExpertThreads;
        if (adaptive) {
            auto* adaptive_activations = reinterpret_cast<float*>(grouped_io);
            sparse_moe_decode_launch_d3_small_t(input_slice, weights, ids, adaptive_activations,
                                                tokens, SparseMoeSmallTD3Schedule::Paths3, stream,
                                                route_job_count);
            sparse_moe_decode_launch_d4_small_t(
                weights, output_slice, ids, alpha, shared_scale, adaptive_activations, tokens,
                SparseMoeSmallTD4Schedule::Rows4, stream, route_job_count);
            // adaptive implies a Q5/Q6 routed down, and prefill_min_tokens admits those only
            // with a Q4 routed gate/up, so this path is always the indexed one.
            sparse_moe_prefill_index_kernel<true><<<index_blocks, kExpertThreads, 0, stream>>>(
                ids, local_rank, packed_index, tile_bases, packed_token, assignments,
                route_job_count);
        } else if (needs_packed_token) {
            if (tiled_index) {
                static_assert(kExpertThreads == kExperts);
                constexpr int span = kExpertThreads * kMapItems;
                sparse_tile_index<<<(assignments + span - 1) / span, kExpertThreads, 0, stream>>>(
                    ids, local_rank, tile_bases, route_tiles, assignments, route_job_bn, offsets,
                    route_job_experts, route_job_columns, route_job_count, packed_index,
                    packed_token);
            } else if (!fused_route && !index_in_scan) {
                sparse_moe_prefill_index_kernel<false><<<index_blocks, kExpertThreads, 0, stream>>>(
                    ids, local_rank, packed_index, tile_bases, packed_token, assignments, nullptr);
            }
        } else if (gather_by_token(tokens, device_class())) {
            const dim3 grid(tokens, kHidden / (8 * kGatherThreads));
            gather_token_kernel<<<grid, kGatherThreads, 0, stream>>>(
                input, ids, local_rank, packed_index, tile_bases, grouped_io);
        } else {
            sparse_moe_prefill_gather_kernel<false><<<assignments, kExpertThreads, 0, stream>>>(
                input, ids, local_rank, packed_index, tile_bases, grouped_io, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        if (nvfp4) {
#ifndef NINFERNO_WITHOUT_NVFP4
            const Nvfp4PrefillPlanes planes{
                static_cast<std::uint8_t*>(workspace.nvfp4_input_codes.data),
                static_cast<std::uint8_t*>(workspace.nvfp4_input_scales.data),
                static_cast<std::uint8_t*>(workspace.nvfp4_routed_codes.data),
                static_cast<std::uint8_t*>(workspace.nvfp4_routed_scales.data),
                static_cast<std::uint8_t*>(workspace.nvfp4_shared_codes.data),
                static_cast<std::uint8_t*>(workspace.nvfp4_shared_scales.data)};
            launch_sparse_moe_prefill_nvfp4(
                input, weights, output, tokens, assignments, max_route_jobs, packed_token, offsets,
                route_job_experts, route_job_columns, route_job_count, packed_index, alpha,
                shared_scale, grouped_io, routed_sum, planes, compact ? tile_bases : nullptr,
                stream);
#endif
            continue;
        }

        const dim3 routed_gate_grid(kIntermediate / (kExpertBM / 2), kExperts);
        // Same predicate that decided whether packed_token was written above.
        if (routed_gate_up_q4) {
            if (wide_plan) {
                sparse_moe_prefill_q4_gate_up_kernel<8, 64>
                    <<<routed_gate_blocks, 8 * 32, 0, stream>>>(
                        input, packed_token, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_gate_codes, routed_gate_scales, routed_activation);
            } else {
                sparse_moe_prefill_q4_gate_up_kernel<4, 32, kExpertStages, GateUpRoute::Packed>
                    <<<routed_gate_blocks, 4 * 32, 0, stream>>>(
                        input, packed_token, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_gate_codes, routed_gate_scales, routed_activation);
                sparse_moe_prefill_q4_gate_up_kernel<4, 32, kGateUpNarrowStages,
                                                     GateUpRoute::Spread>
                    <<<routed_gate_blocks, 4 * 32, 0, stream>>>(
                        input, packed_token, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_gate_codes, routed_gate_scales, routed_activation);
            }
        } else if (weights.routed_gate_up.qtype == QType::Q8_G32_FP16) {
            sparse_moe_prefill_q8_gate_up_kernel<true>
                <<<routed_gate_grid, kExpertThreads, 0, stream>>>(
                    grouped_io, offsets, routed_gate_codes, routed_gate_scales, routed_activation,
                    tokens, nullptr);
        } else {
            throw std::invalid_argument("sparse_moe prefill: unsupported gate/up codec");
        }
        CUDA_CHECK(cudaGetLastError());

        const dim3 shared_gate_grid(kIntermediate / (kExpertBM / 2),
                                    (tokens + kExpertBN - 1) / kExpertBN);
        if (adaptive) {
            sparse_moe_prefill_q8_gate_up_kernel<false, true>
                <<<shared_gate_grid, kExpertThreads, 0, stream>>>(
                    input, nullptr, shared_gate_codes, shared_gate_scales, shared_activation,
                    tokens, route_job_count);
        } else if (short_shared_gate(tokens, execution.multiprocessor_count)) {
            shared_gate_packet<<<dim3(kIntermediate / 16, (tokens + 7) / 8), 32, 0, stream>>>(
                input, tokens, shared_gate_codes, shared_gate_scales, shared_activation);
        } else {
            sparse_moe_prefill_q8_gate_up_kernel<false, false>
                <<<shared_gate_grid, kExpertThreads, 0, stream>>>(
                    input, nullptr, shared_gate_codes, shared_gate_scales, shared_activation,
                    tokens, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        const dim3 routed_down_grid(kHidden / kExpertBM, kExperts);
        switch (weights.routed_down.qtype) {
        case QType::Q5_G64_FP16:
            if (wide_plan) {
                sparse_moe_prefill_qx_down_kernel<Q5DownMma, 8, 64>
                    <<<routed_down_blocks, 8 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_down_codes, routed_down_high, routed_down_scales,
                        grouped_io);
            } else {
                sparse_moe_prefill_qx_down_kernel<Q5DownMma, 4, 32>
                    <<<routed_down_blocks, 4 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_down_codes, routed_down_high, routed_down_scales,
                        grouped_io);
            }
            break;
        case QType::Q6_G64_FP16:
            if (wide_plan) {
                sparse_moe_prefill_qx_down_kernel<Q6DownMma, 8, 64>
                    <<<routed_down_blocks, 8 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_down_codes, routed_down_high, routed_down_scales,
                        grouped_io);
            } else {
                sparse_moe_prefill_qx_down_kernel<Q6DownMma, 4, 32>
                    <<<routed_down_blocks, 4 * 32, 0, stream>>>(
                        routed_activation, offsets, route_job_experts, route_job_columns,
                        route_job_count, routed_down_codes, routed_down_high, routed_down_scales,
                        grouped_io);
            }
            break;
        case QType::Q8_G32_FP16:
            sparse_moe_prefill_q8_down_kernel<true>
                <<<routed_down_grid, kExpertThreads, 0, stream>>>(
                    routed_activation, offsets, routed_down_codes, routed_down_scales, grouped_io,
                    nullptr, nullptr, nullptr, tokens, nullptr);
            break;
        default:
            throw std::invalid_argument("sparse_moe prefill: unsupported down codec");
        }
        CUDA_CHECK(cudaGetLastError());

        if (!adaptive && short_shared_down(tokens, execution.multiprocessor_count)) {
            shared_down_fold<<<dim3(kHidden / 32, (tokens + 7) / 8), 32, 0, stream>>>(
                shared_activation, tokens, shared_down_codes, shared_down_scales, grouped_io,
                packed_index, alpha, shared_scale, output);
            CUDA_CHECK(cudaGetLastError());
            continue;
        }

        if (adaptive) {
            sparse_moe_prefill_reduce_kernel<true><<<tokens, kExpertThreads, 0, stream>>>(
                grouped_io, packed_index, alpha, routed_sum, route_job_count);
        } else {
            sparse_moe_prefill_reduce_kernel<false>
                <<<tokens * kReduceStrips, kReduceThreads, 0, stream>>>(grouped_io, packed_index,
                                                                        alpha, routed_sum, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        const dim3 shared_down_grid(kHidden / kExpertBM, (tokens + kExpertBN - 1) / kExpertBN);
        if (adaptive) {
            sparse_moe_prefill_q8_down_kernel<false, true>
                <<<shared_down_grid, kExpertThreads, 0, stream>>>(
                    shared_activation, nullptr, shared_down_codes, shared_down_scales, nullptr,
                    routed_sum, shared_scale, output, tokens, route_job_count);
        } else {
            sparse_moe_prefill_q8_down_kernel<false, false>
                <<<shared_down_grid, kExpertThreads, 0, stream>>>(
                    shared_activation, nullptr, shared_down_codes, shared_down_scales, nullptr,
                    routed_sum, shared_scale, output, tokens, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninferno::ops::detail
