// Prefill route of the Gemma 4 sparse MoE: a tensor-core router, grouping of
// the assignments by expert, grouped gate/up and down GEMMs over the packed
// columns, and a rank-ordered reduction. The grouped GEMMs come in two tiers:
// A4 (activations encoded to NVFP4, block-scaled e2m1 MMA) and A16 (BF16
// activations against weights decoded to BF16, which is exact for NVFP4).

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include "ops/gemma4_moe/gemma4_moe_common.cuh"
#include "ops/gemma4_moe/gemma4_moe_internal.h"
// The A4 tier (kind::mxf4nvf4) is Blackwell-only; the Ada and Ampere builds keep this TU for its
// A16 tier and must not even parse the W4A4 kernel header.
#ifndef NINFERNO_WITHOUT_NVFP4
#    include "ops/linear/nvfp4/nvfp4_a4_mma.cuh"
#    include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#    include "ops/linear/nvfp4/nvfp4_geometry.h"
#    include "ops/linear/nvfp4/nvfp4_layout.h"
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::gemma4 {
namespace {

// ---- router -------------------------------------------------------------------------------------
// logits[t, e] = (R[e] . (x_t * scale)) * 2816^-0.5 / rms(x_t). The product
// x*scale is split into a BF16 head and a BF16 tail and both go through the
// MMA, so the logit carries about sixteen significant bits of the product
// rather than eight: selection then agrees with the FP32 router of the smaller
// routes except at genuine near-ties.
constexpr int kRouterBM      = kRouterTileTokens;  // tokens per block
constexpr int kRouterBN      = kRouterTileExperts; // experts per block
constexpr int kRouterBK      = 64;
constexpr int kRouterWarps   = 4; // each warp: 16 tokens x 16 experts
constexpr int kRouterThreads = kRouterWarps * 32;
static_assert(kRouterKTiles * kRouterBK == kHidden);

// blockIdx.z is a slice of K: the block writes its partial dot products and,
// from the first expert tile, its partial sums of squares; the consumer adds
// the slices (RouterPartials).
template <bool Pipeline>
__global__ __launch_bounds__(kRouterThreads) void router_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ router,
    const float* __restrict__ router_scale, float* __restrict__ dot_out,
    float* __restrict__ square_out, int tokens) {
    constexpr int depth = Pipeline ? 4 : 2;
    __shared__ __align__(16) __nv_bfloat16 weight_tile[depth][kRouterBN * kRouterBK];
    __shared__ __align__(16) __nv_bfloat16 head_tile[2][kRouterBM * kRouterBK];
    __shared__ __align__(16) __nv_bfloat16 tail_tile[2][kRouterBM * kRouterBK];

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    const int split   = static_cast<int>(blockIdx.z);
    const int k_count = kRouterKTiles / static_cast<int>(gridDim.z);
    const int k_first = split * k_count;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int token0  = static_cast<int>(blockIdx.x) * kRouterBM;
    const int expert0 = static_cast<int>(blockIdx.y) * kRouterBN;
    // Staging of the activation: one sixteen-byte chunk a thread.
    const int stage_token = tid >> 3;
    const int stage_chunk = tid & 7;
    const bool token_live = token0 + stage_token < tokens;
    const __nv_bfloat16* token_row =
        x + static_cast<std::int64_t>(token_live ? token0 + stage_token : 0) * kHidden;

    auto stage_weight = [&](int slot, int k_tile) {
        for (int item = tid; item < kRouterBN * (kRouterBK / 8); item += kRouterThreads) {
            const int row   = item >> 3;
            const int chunk = item & 7;
            cp_async<16, Cache::cg>(
                &weight_tile[slot][row * kRouterBK + gemm_swz64(row, chunk * 8)],
                router + static_cast<std::int64_t>(expert0 + row) * kHidden + k_tile * kRouterBK +
                    chunk * 8);
        }
        cp_commit();
    };
    float square = 0.0F;

    struct Packet {
        uint4 x;
        float4 a, b;
    };

    auto load_x = [&](Packet& packet, int k_tile) {
        const int h = k_tile * kRouterBK + stage_chunk * 8;
        packet.x    = token_live ? load_vec<uint4>(token_row + h) : make_uint4(0, 0, 0, 0);
        packet.a    = load_vec<float4>(router_scale + h);
        packet.b    = load_vec<float4>(router_scale + h + 4);
    };
    auto store_x = [&](int slot, const Packet& packet) {
        const auto& [pending_x, pending_s0, pending_s1] = packet;
        float value[8];
        bf16x8_to_float(pending_x, value);
        const float scale[8]{pending_s0.x, pending_s0.y, pending_s0.z, pending_s0.w,
                             pending_s1.x, pending_s1.y, pending_s1.z, pending_s1.w};
        std::uint32_t head[4], tail[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float v0             = value[2 * pair] * scale[2 * pair];
            const float v1             = value[2 * pair + 1] * scale[2 * pair + 1];
            const __nv_bfloat162 top   = __floats2bfloat162_rn(v0, v1);
            const float2 top_f         = __bfloat1622float2(top);
            const __nv_bfloat162 below = __floats2bfloat162_rn(v0 - top_f.x, v1 - top_f.y);
            head[pair]                 = *reinterpret_cast<const std::uint32_t*>(&top);
            tail[pair]                 = *reinterpret_cast<const std::uint32_t*>(&below);
            square                     = fmaf(value[2 * pair], value[2 * pair], square);
            square                     = fmaf(value[2 * pair + 1], value[2 * pair + 1], square);
        }
        const int at = stage_token * kRouterBK + gemm_swz64(stage_token, stage_chunk * 8);
        store_vec(&head_tile[slot][at], make_uint4(head[0], head[1], head[2], head[3]));
        store_vec(&tail_tile[slot][at], make_uint4(tail[0], tail[1], tail[2], tail[3]));
    };

    float acc[2][4] = {};
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) << 3;

    auto product = [&](int slot, int weight) {
#pragma unroll
        for (int k16 = 0; k16 < kRouterBK / 16; ++k16) {
            unsigned head[4], tail[4];
            const int col = k16 * 16 + a_col;
            ldmatrix_x4(head[0], head[1], head[2], head[3],
                        smem_addr(&head_tile[slot][a_row * kRouterBK + gemm_swz64(a_row, col)]));
            ldmatrix_x4(tail[0], tail[1], tail[2], tail[3],
                        smem_addr(&tail_tile[slot][a_row * kRouterBK + gemm_swz64(a_row, col)]));
#pragma unroll
            for (int n8 = 0; n8 < 2; ++n8) {
                const int row = warp * 16 + n8 * 8 + b_row;
                unsigned b[2];
                ldmatrix_x2(
                    b[0], b[1],
                    smem_addr(
                        &weight_tile[weight][row * kRouterBK + gemm_swz64(row, k16 * 16 + b_col)]));
                mma_bf16(acc[n8][0], acc[n8][1], acc[n8][2], acc[n8][3], head[0], head[1], head[2],
                         head[3], b[0], b[1]);
                mma_bf16(acc[n8][0], acc[n8][1], acc[n8][2], acc[n8][3], tail[0], tail[1], tail[2],
                         tail[3], b[0], b[1]);
            }
        }
    };
    if constexpr (Pipeline) {
        constexpr int tiles = kRouterKTiles / kPrefillRouterSplits;
        Packet ahead[depth];
#pragma unroll
        for (int s = 0; s < depth - 1; ++s) {
            stage_weight(s, k_first + s);
            load_x(ahead[s], k_first + s);
        }
#pragma unroll
        for (int step = 0; step < tiles; ++step) {
            store_x(step & 1, ahead[step % depth]);
            cp_wait<depth - 2>();
            __syncthreads();
            // The previous weight slot is now dead in all warps.
            const int next = step + depth - 1;
            if (next < tiles) {
                stage_weight(next % depth, k_first + next);
                load_x(ahead[next % depth], k_first + next);
            } else
                cp_commit();
            product(step & 1, step % depth);
        }
    } else {
        Packet pending;
        stage_weight(0, k_first);
        load_x(pending, k_first);
        store_x(0, pending);
#pragma unroll 1
        for (int step = 0; step < k_count; ++step) {
            const int slot = step & 1;
            cp_wait<0>();
            __syncthreads();
            const bool more = step + 1 < k_count;
            if (more) {
                stage_weight(slot ^ 1, k_first + step + 1);
                load_x(pending, k_first + step + 1);
            }
            product(slot, slot);
            if (more) store_x(slot ^ 1, pending);
        }
    }
    square = warp_sum<8>(square);
    if (blockIdx.y == 0 && stage_chunk == 0 && token_live) {
        square_out[static_cast<std::int64_t>(split) * tokens + token0 + stage_token] = square;
    }
    const int gid = lane >> 2;
    const int lid = lane & 3;
#pragma unroll
    for (int n8 = 0; n8 < 2; ++n8) {
        const int expert = expert0 + warp * 16 + n8 * 8 + 2 * lid;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int token = token0 + gid + half * 8;
            if (token < tokens) {
                float* destination =
                    dot_out + (static_cast<std::int64_t>(split) * tokens + token) * kExperts +
                    expert;
                store_vec(destination, make_float2(acc[n8][2 * half], acc[n8][2 * half + 1]));
            }
        }
    }
}

bool router_pipeline(int tokens, int splits, int sms) {
    const int blocks = (tokens + kRouterBM - 1) / kRouterBM;
    return NINFERNO_BUILD_ARCH >= 80 && splits == kPrefillRouterSplits &&
           blocks * (kExperts / kRouterBN) * kPrefillRouterSplits <= sms;
}
__device__ __forceinline__ int warp_inclusive_scan(int value) {
    const int lane = threadIdx.x & 31;
    int inclusive  = value;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int carried = __shfl_up_sync(kFullWarpMask, inclusive, offset);
        if (lane >= offset) { inclusive += carried; }
    }
    return inclusive;
}

// ---- grouping -----------------------------------------------------------------------------------
// Selection writes a rank local to its eight-token tile; the scan turns the
// tile counts into bases, then the scatter publishes where every assignment
// landed. The order inside an expert's run carries no numerics: every packed
// column is computed on its own and read back through packed_index in rank
// order.
__global__ __launch_bounds__(kRouteTile * 32) void select_count_kernel(
    RouterPartials router, float eps, const float* __restrict__ expert_scale, int tokens,
    int* __restrict__ ids, float* __restrict__ route_weights, int* __restrict__ local_rank,
    int* __restrict__ tile_counts) {
    __shared__ int counts[kExperts];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < kExperts) { counts[tid] = 0; }
    __syncthreads();
    const int token = static_cast<int>(blockIdx.x) * kRouteTile + warp;
    if (token < tokens) {
        const int id = publish_group_rank<kPrefillRouterSplits>(router, token, eps, expert_scale,
                                                                ids, route_weights);
        if (lane < kTopK) local_rank[token * kTopK + lane] = atomicAdd(&counts[id], 1);
    }
    __syncthreads();
    if (tid < kExperts) {
        tile_counts[static_cast<std::int64_t>(blockIdx.x) * kExperts + tid] = counts[tid];
    }
}

__device__ __forceinline__ int block128_exclusive_scan(int value, int* totals) {
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = (tid % kExperts) >> 5;
    const int inclusive = warp_inclusive_scan(value);
    if (lane == 31) { totals[warp] = inclusive; }
    __syncthreads();
    int base = 0;
    for (int w = 0; w < warp; ++w) { base += totals[w]; }
    return base + inclusive - value;
}

// One CTA owns a contiguous interval of tiles. The selector
// supplied local ranks, so a CTA only needs the total and the
// number of slots before its interval for each expert.
template <int Tiles, int Threads>
__global__ __launch_bounds__(Threads) void tile_prefix(
    const int* __restrict__ counts, int tiles, int* __restrict__ offsets, int* __restrict__ experts,
    int* __restrict__ columns, int* __restrict__ jobs, const int* __restrict__ ids,
    const int* __restrict__ local_rank, int assignments, int* __restrict__ index,
    int* __restrict__ token, int* __restrict__ expert) {
    static_assert(kExperts == 128 && kRouteTile == 8 && kTopK == 8);
    static_assert(Tiles == 8 || Tiles == 16);
    static_assert(Threads == 512);
    // Each token selects an expert at most once. Both packed
    // sums below therefore fit without carry or signed overflow.
    static_assert(kSliceMax < (1 << 15) && kSliceMax * kTopK < (1 << 16));
    static_assert(kSliceMax * kTopK / kJobColumns + kExperts < (1 << 15));
    constexpr int stripes = Threads / kExperts;
    constexpr int items   = Tiles * kRouteTile * kTopK / Threads;
    __shared__ int sums[stripes][kExperts], totals[stripes][kExperts / 32];
    __shared__ int bases[Tiles][kExperts];
    const int tid = threadIdx.x, stripe = tid / kExperts, e = tid % kExperts;
    const int tile  = blockIdx.x * Tiles;
    const int start = tile * kRouteTile * kTopK;
    int id[items], position[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int a = start + tid + i * Threads;
        if (a < assignments) {
            id[i]       = ids[a];
            position[i] = local_rank[a];
        }
    }
    // Low half counts the entire slice. High half counts the
    // preceding tiles. Read the local counts alongside this sweep.
    int sum = 0;
#pragma unroll 8
    for (int t = stripe; t < tiles; t += stripes) {
        int n = counts[t * kExperts + e];
        sum += n + (t < tile ? n << 16 : 0);
    }
    sums[stripe][e] = sum;
    int local[Tiles / stripes];
#pragma unroll
    for (int t = 0; t < Tiles / stripes; ++t) {
        const int k = tile + stripe * (Tiles / stripes) + t;
        local[t]    = k < tiles ? counts[k * kExperts + e] : 0;
    }
    __syncthreads();
    int total = 0;
#pragma unroll
    for (int s = 0; s < stripes; ++s) total += sums[s][e];
    const int count  = total & 65535;
    const int size   = (count + kJobColumns - 1) / kJobColumns;
    const int packed = block128_exclusive_scan((size << 16) | count, totals[stripe]);
    const int offset = packed & 65535, job = packed >> 16;
    int cursor = offset + (total >> 16);
    int own    = 0;
#pragma unroll
    for (int n : local) own += n;
    // The scan barrier retired the previous sums. Reuse them
    // to start each stripe after the preceding local stripes.
    sums[stripe][e] = own;
    __syncthreads();
#pragma unroll
    for (int s = 0; s < stripes - 1; ++s)
        if (s < stripe) cursor += sums[s][e];
#pragma unroll
    for (int t = 0; t < Tiles / stripes; ++t) {
        bases[stripe * (Tiles / stripes) + t][e] = cursor;
        cursor += local[t];
    }
    // Only the first block publishes offsets and jobs. All
    // blocks exchange their own tile bases before scattering.
    if (!blockIdx.x) {
        if (!stripe) {
            offsets[e] = offset;
            if (e == kExperts - 1) offsets[kExperts] = offset + count;
        }
        for (int j = stripe; j < size; j += stripes) {
            experts[job + j] = e;
            columns[job + j] = j * kJobColumns;
        }
        int touched = __syncthreads_count(stripe == 0 && count > 0);
        if (tid == kExperts - 1) {
            jobs[0] = job + size;
            jobs[1] = touched;
        }
    } else {
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int a = start + tid + i * Threads;
        if (a < assignments) {
            const int p = bases[(tid + i * Threads) / (kRouteTile * kTopK)][id[i]] + position[i];
            index[a]    = p;
            token[p]    = a / kTopK;
            expert[p]   = id[i];
        }
    }
}

// Up to four jobs per expert, a single CTA can keep the complete tile map in shared
// memory. Let the scatter threads fetch ids and ranks while the first four warps scan.
// Larger maps use the distributed prefix above.
template <int Tiles, int Threads>
__global__ __launch_bounds__(Threads) void scan_scatter_kernel(
    const int* __restrict__ tile_counts, int route_tiles, int* __restrict__ offsets,
    int* __restrict__ job_experts, int* __restrict__ job_columns, int* __restrict__ job_count,
    const int* __restrict__ ids, const int* __restrict__ local_rank, int assignments,
    int* __restrict__ packed_index, int* __restrict__ packed_token,
    int* __restrict__ packed_expert) {
    static_assert(kExperts == 128 && kRouteTile == 8 && kTopK == 8 && kJobColumns == 64);
    static_assert(Tiles == 8 || Tiles == 16 || Tiles == 32);
    static_assert(Threads % kExperts == 0);
    // Each token selects distinct experts, so an expert can receive at most one
    // assignment per token. For a single job, scatter directly to the short outputs.
    constexpr int kMaxJobs = Tiles * kRouteTile / kJobColumns;
    constexpr int kColumns = Tiles * kRouteTile * kTopK;
    constexpr int kWidth   = kMaxJobs == 4 ? 2 : 1;
    constexpr int kItems   = kColumns / (Threads * kWidth);
    static_assert(kItems * Threads * kWidth == kColumns);
    __shared__ int warp_totals[kExperts / 32];
    __shared__ int bases[Tiles][kExperts];
    __shared__ int ordered[kMaxJobs > 1 ? kColumns : 1];

    const int tid = static_cast<int>(threadIdx.x);
    // Both streams are independent of tile_counts. Keep them separate until
    // scatter so packing a rank cannot stall the count loads.
    int2 pair[kItems][kWidth];
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int a = (tid + i * Threads) * kWidth;
        if (a < assignments) {
            if constexpr (kWidth == 2) {
                // Both arrays start at a 256-byte boundary. The last token, too,
                // contributes eight assignments, so no pair straddles the end.
                const int2 id   = load_vec<int2>(ids + a);
                const int2 rank = load_vec<int2>(local_rank + a);
                pair[i][0]      = make_int2(id.x, rank.x);
                pair[i][1]      = make_int2(id.y, rank.y);
            } else {
                pair[i][0] = make_int2(ids[a], local_rank[a]);
            }
        }
    }

    int counts[Tiles];
    int count = 0;
    if (tid < kExperts) {
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            counts[t] = t < route_tiles ? tile_counts[t * kExperts + tid] : 0;
        }
#pragma unroll
        for (int t = 0; t < Tiles; ++t) count += counts[t];
    }
    const int jobs =
        kMaxJobs == 1 ? static_cast<int>(count != 0) : (count + kJobColumns - 1) / kJobColumns;
    // Only the first four warps scan. Keep the barrier outside the branch so
    // the scatter-only warps also arrive before any tile base can be consumed.
    const int warp  = tid >> 5;
    const int local = (jobs << 16) | count;
    int prefix      = 0;
    if (tid < kExperts) {
        prefix = warp_inclusive_scan(local);
        if ((tid & 31) == 31) warp_totals[warp] = prefix;
    }
    __syncthreads();
    int job_end = 0;
    if (tid < kExperts) {
        prefix -= local;
#pragma unroll
        for (int w = 0; w < kExperts / 32 - 1; ++w) {
            if (w < warp) prefix += warp_totals[w];
        }
        const int job_begin = prefix >> 16;
        int cursor          = prefix & 0xFFFF;
        offsets[tid]        = cursor;
        if (tid == kExperts - 1) offsets[kExperts] = cursor + count;
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            if (t < route_tiles) {
                bases[t][tid] = cursor;
                cursor += counts[t];
            }
        }
#pragma unroll
        for (int j = 0; j < kMaxJobs; ++j) {
            if (j < jobs) {
                job_experts[job_begin + j] = tid;
                job_columns[job_begin + j] = j * kJobColumns;
            }
        }
        job_end = job_begin + jobs;
    }
    // Publishes all tile bases. The other CTA threads contribute zero to touched.
    const int touched = __syncthreads_count(count > 0);
    if (tid == kExperts - 1) {
        job_count[0] = job_end;
        job_count[1] = touched;
    }

#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int a = (tid + i * Threads) * kWidth;
        if (a < assignments) {
#pragma unroll
            for (int j = 0; j < kWidth; ++j) {
                const int expert    = pair[i][j].x;
                const int rank      = pair[i][j].y;
                const int token     = (a + j) / kTopK;
                const int packed    = bases[token / kRouteTile][expert] + rank;
                packed_index[a + j] = packed;
                if constexpr (kMaxJobs > 1) {
                    ordered[packed] = (token << 8) | expert;
                } else {
                    packed_token[packed]  = token;
                    packed_expert[packed] = expert;
                }
            }
        }
    }
    if constexpr (kMaxJobs > 1) {
        // The atomic local ranks enumerate each tile's expert run exactly once.
        // Consume that permutation in packed order for two coalesced outputs.
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kColumns / Threads; ++i) {
            const int a = tid + i * Threads;
            if (a < assignments) {
                const int value  = ordered[a];
                packed_token[a]  = value >> 8;
                packed_expert[a] = value & 255;
            }
        }
    }
}

// ---- jobs ---------------------------------------------------------------------------------------
// One grid row a job: an expert's slice of packed columns. Both tiers' grouped GEMMs read it.
struct Jobs {
    const int* __restrict__ experts;
    const int* __restrict__ columns;
    const int* __restrict__ count;

    __device__ __forceinline__ int expert() const { return experts[blockIdx.y]; }

    __device__ __forceinline__ int column_base() const { return columns[blockIdx.y]; }

    __device__ __forceinline__ bool live() const { return static_cast<int>(blockIdx.y) < count[0]; }
};

// The A4 tier (kind::mxf4nvf4) exists only in the build with the NVFP4 family; everything from
// here to the A16 GEMM is its encoding, schedules and epilogues.
#ifndef NINFERNO_WITHOUT_NVFP4

// ---- A4 input encoding --------------------------------------------------------------------------
// Per expert: every packed column is the hidden state of its token encoded
// against its expert's checkpoint divisor, sixteen values a thread.
// Only the E2M1 code is consumed. In [1/8,8] the quotient
// has a denominator dividing an odd integer <= 15 after binary
// scaling, since s is E4M3. Its distance from a binary32 midpoint
// is at least 1/30 ulp. A power-of-two divisor is an exact shift.
// With h rounded down, 1-s*h is exact and below 2^-23. Thus
// h + h*(1-s*h) misses 1/s by a relative error below 2^-46
// before rounding the two low products. Their extra error is
// below 2^-45. The final FMA gives the same rounded quotient.
// Outside this range both results round to zero or saturation.
// The nonnegative low term also preserves signed zeros.
__device__ __forceinline__ float split_quotient(float numerator, float high, float low) {
    return __fmaf_rn(numerator, high, __fmul_rn(numerator, low));
}

__device__ __forceinline__ Nvfp4QuantizedK16 expert_a4_group(const __nv_bfloat16* source, float d) {
    const auto a            = load_vec<uint4>(source);
    const auto b            = load_vec<uint4>(source + 8);
    const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float2 values[8];
    float peak = 0.f;
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        values[p] = bf16x2_bits_to_float2(words[p]);
        peak      = fmaxf(peak, fmaxf(fabsf(values[p].x), fabsf(values[p].y)));
    }
    const float top = __fmul_rn(peak, d);
    // Exceptional products retain the ordinary division path.
    if (!(top >= 0.f && isfinite(top))) return quantize_nvfp4_k16_bits(words, d);
    Nvfp4QuantizedK16 out{};
    out.scale = __nv_cvt_float_to_fp8(__fdiv_rn(top, 6.f), __NV_SATFINITE, __NV_E4M3);
    if (!out.scale) return out;
    const float s    = decode_nvfp4_e4m3(out.scale);
    const float high = __frcp_rd(s);
    const float low  = __fmul_rn(high, __fmaf_rn(-s, high, 1.f));
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        values[p].x = split_quotient(__fmul_rn(values[p].x, d), high, low);
        values[p].y = split_quotient(__fmul_rn(values[p].y, d), high, low);
    }
    pack_nvfp4_e2m1x16(values, out.codes_lo, out.codes_hi);
    return out;
}

constexpr int kExpertPackThreads = 128;

__global__ __launch_bounds__(kExpertPackThreads) void quantize_per_expert_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ packed_token,
    const int* __restrict__ packed_expert, const float* __restrict__ divisors, int assignments,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    constexpr int kGroups = kHidden / 16;
    const int task =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (task >= assignments * kGroups) { return; }
    const int packed                  = task / kGroups;
    const int group                   = task - packed * kGroups;
    const Nvfp4QuantizedK16 quantized =
        expert_a4_group(x + static_cast<std::int64_t>(packed_token[packed]) * kHidden + group * 16,
                        divisors[packed_expert[packed]]);
    store_vec(codes + static_cast<std::int64_t>(packed) * (kHidden / 2) + group * 8,
              make_uint2(quantized.codes_lo, quantized.codes_hi));
    scales[static_cast<std::int64_t>(packed) * kGroups + group] = quantized.scale;
}

// Per token: one encoding of each token, against a divisor taken from its own
// largest magnitude so that its largest block lands exactly on the top of the
// e4m3 range.
constexpr int kQuantizeTokenThreads = kHidden / 16; // 176

__global__ __launch_bounds__(kQuantizeTokenThreads) void quantize_per_token_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, float* __restrict__ token_divisor) {
    __shared__ float warp_max_abs[(kQuantizeTokenThreads + 31) / 32];
    const int token             = static_cast<int>(blockIdx.x);
    const int group             = static_cast<int>(threadIdx.x);
    const int lane              = group & 31;
    const int warp              = group >> 5;
    const __nv_bfloat16* source = x + static_cast<std::int64_t>(token) * kHidden + group * 16;
    const uint4 packed0         = load_vec<uint4>(source);
    const uint4 packed1         = load_vec<uint4>(source + 8);
    const std::uint32_t represented[8]{packed0.x, packed0.y, packed0.z, packed0.w,
                                       packed1.x, packed1.y, packed1.z, packed1.w};
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const float2 value = bf16x2_bits_to_float2(represented[pair]);
        max_abs            = fmaxf(max_abs, fmaxf(fabsf(value.x), fabsf(value.y)));
    }
    max_abs = warp_max(max_abs);
    if (lane == 0) { warp_max_abs[warp] = max_abs; }
    __syncthreads();
    float token_max = 0.0F;
#pragma unroll
    for (int w = 0; w < (kQuantizeTokenThreads + 31) / 32; ++w) {
        token_max = fmaxf(token_max, warp_max_abs[w]);
    }
    const float divisor               = token_max > 0.0F ? 2688.0F / token_max : 1.0F;
    const Nvfp4QuantizedK16 quantized = quantize_nvfp4_k16_bits(represented, divisor);
    store_vec(codes + static_cast<std::int64_t>(token) * (kHidden / 2) + group * 8,
              make_uint2(quantized.codes_lo, quantized.codes_hi));
    scales[static_cast<std::int64_t>(token) * kQuantizeTokenThreads + group] = quantized.scale;
    if (group == 0) { token_divisor[token] = divisor; }
}

// ---- A4 grouped GEMMs: policies for the shared W4A4 MMA kernel ----------------------------------
using GateUpGeometry = Nvfp4Geometry<kGateUpTotal, kHidden>;
using DownGeometry   = Nvfp4Geometry<kDownTotal, kInter>;

using A4GateUpSchedule = Nvfp4A4MmaSchedule<64, 128, 128, 2, 4, 2, 3>;
using A4DownSchedule   = Nvfp4A4MmaSchedule<64, 128, 64, 2, 4, 4, 3>;
// Half the rows a CTA: a job is one expert's column tile, and with a few tokens an expert the
// weights are the whole cost, so twice the CTAs a job read the same bytes with twice the loads in
// flight. An option until it is timed against the wide tile (PrefillOptions::narrow).
using A4GateUpNarrowSchedule = Nvfp4A4MmaSchedule<64, 64, 128, 2, 2, 3, 3>;
using A4DownNarrowSchedule   = Nvfp4A4MmaSchedule<64, 64, 64, 2, 2, 4, 3>;

template <class Schedule>
struct ScheduleTag {
    using type = Schedule;
};

struct GateUpRaster {
    Jobs jobs;

    __device__ __forceinline__ void blocks(int& block_row, int& block_token) const {
        block_row   = static_cast<int>(blockIdx.x);
        block_token = jobs.column_base() / kJobColumns;
    }

    __device__ __forceinline__ bool live() const { return jobs.live(); }
};

template <int BlockN>
struct DownRaster {
    Jobs jobs;

    __device__ __forceinline__ void blocks(int& block_row, int& block_token) const {
        block_row   = jobs.expert() * (kHidden / BlockN) + static_cast<int>(blockIdx.x);
        block_token = jobs.column_base() / kJobColumns;
    }

    __device__ __forceinline__ bool live() const { return jobs.live(); }
};

template <int RowsPerBranch>
struct GateUpRows {
    static constexpr bool kContiguous   = false;
    static constexpr bool kPaired       = true;
    static constexpr int kRowsPerBranch = RowsPerBranch;
    Jobs jobs;

    __device__ __forceinline__ int weight_row(int row_begin, int local_row, int) const {
        const int within = row_begin + (local_row & (kRowsPerBranch - 1)) +
                           (local_row >= kRowsPerBranch ? kInter : 0);
        return jobs.expert() * kGateUpRows + within;
    }
};

// Columns already in packed order: an offset into the expert's run.
struct PackedTokens {
    const int* __restrict__ offsets;
    Jobs jobs;

    __device__ __forceinline__ int source_token(int column) const {
        return offsets[jobs.expert()] + column;
    }

    __device__ __forceinline__ int active_tokens(int) const {
        const int expert = jobs.expert();
        return offsets[expert + 1] - offsets[expert];
    }
};

// Columns gathered from a token-ordered plane through the route.
struct GatheredTokens {
    const int* __restrict__ packed_token;
    const int* __restrict__ offsets;
    Jobs jobs;

    __device__ __forceinline__ int source_token(int column) const {
        return packed_token[offsets[jobs.expert()] + column];
    }

    __device__ __forceinline__ int active_tokens(int) const {
        const int expert = jobs.expert();
        return offsets[expert + 1] - offsets[expert];
    }
};

// Both divisors of the expert: the weight's and the activation's. A per-token
// activation divisor is looked up through the column's token instead.
struct GateUpEpilogue {
    const float* __restrict__ weight_divisors;
    const float* __restrict__ input_divisors;
    const float* __restrict__ token_divisors;
    const int* __restrict__ packed_token;
    const int* __restrict__ offsets;
    Jobs jobs;

    __device__ __forceinline__ float apply(std::int32_t, std::int32_t column, float value) const {
        const int expert  = jobs.expert();
        const float input = token_divisors != nullptr
                                ? token_divisors[packed_token[offsets[expert] + column]]
                                : input_divisors[expert];
        return value / (weight_divisors[expert] * input);
    }
};

struct DownEpilogue {
    const float* __restrict__ weight_divisors;
    const float* __restrict__ input_divisors;
    Jobs jobs;

    __device__ __forceinline__ float apply(std::int32_t, std::int32_t, float value) const {
        const int expert = jobs.expert();
        return value / (weight_divisors[expert] * input_divisors[expert]);
    }
};

union Bf16Pair {
    unsigned bits;
    __nv_bfloat162 values;
};

__device__ __forceinline__ unsigned geglu_pair(unsigned gate_bits, unsigned up_bits) {
    const Bf16Pair gate{gate_bits};
    const Bf16Pair up{up_bits};
    const float2 g = __bfloat1622float2(gate.values);
    const float2 u = __bfloat1622float2(up.values);
    Bf16Pair result;
    result.values = __floats2bfloat162_rn(gelu_tanh(g.x) * u.x, gelu_tanh(g.y) * u.y);
    return result.bits;
}

// Half an NVFP4 group of the GeGLU product per lane; the neighbouring lane
// holds the other half and completes the group maximum. Encoded against the
// down projection's divisor of the expert.
__device__ __forceinline__ void geglu_store_half_group(std::uint8_t* codes, std::uint8_t* scales,
                                                       std::int64_t packed, std::int32_t row,
                                                       uint4 gate, uint4 up, float divisor) {
    const std::uint32_t bits[4] = {geglu_pair(gate.x, up.x), geglu_pair(gate.y, up.y),
                                   geglu_pair(gate.z, up.z), geglu_pair(gate.w, up.w)};
    float2 values[4];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        values[pair] = bf16x2_bits_to_float2(bits[pair]);
        max_abs      = fmaxf(max_abs, fmaxf(fabsf(values[pair].x), fabsf(values[pair].y)));
    }
    const unsigned pair_mask    = 3U << (threadIdx.x & 31U & ~1U);
    max_abs                     = fmaxf(max_abs, __shfl_xor_sync(pair_mask, max_abs, 1));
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
    store_vec(codes + packed * (kInter / 2) + (group_row >> 1) + half * 4, word);
    if (half == 0) { scales[packed * (kInter / 16) + (group_row >> 4)] = scale; }
}

struct GateUpA4Output {
    std::uint8_t* codes;
    std::uint8_t* scales;
    const int* __restrict__ offsets;
    const float* __restrict__ down_input_divisors;
    Jobs jobs;

    __device__ __forceinline__ void store_pair_vector(std::int32_t row, std::int32_t column,
                                                      uint4 gate, uint4 up) const {
        const int expert = jobs.expert();
        geglu_store_half_group(codes, scales, offsets[expert] + column, row, gate, up,
                               down_input_divisors[expert]);
    }
};

struct DownOutput {
    __nv_bfloat16* data;
    const int* __restrict__ offsets;
    Jobs jobs;

    __device__ __forceinline__ void store_vector(std::int32_t row, std::int32_t column,
                                                 uint4 values) const {
        const int expert          = jobs.expert();
        const std::int64_t packed = offsets[expert] + column;
        store_vec(data + packed * kHidden + (row - expert * kHidden), values);
    }
};

#endif // !NINFERNO_WITHOUT_NVFP4: the A4 tier

// ---- A16 grouped GEMM ---------------------------------------------------------------------------
// BF16 activations against NVFP4 weights decoded to BF16. e2m1 times
// an e4m3 scale has at most five significant bits and stays inside the BF16
// exponent range, so the decoded tile is the stored weight exactly; the divisor
// is applied to the FP32 accumulator.
constexpr int kA16BN      = 128; // weight rows
constexpr int kA16BK      = 64;
constexpr int kA16Stages  = 2;
constexpr int kA16Threads = 256; // eight warps across M and N

enum class A16Mode { GateUp, Down };

template <A16Mode Mode>
struct A16Traits;

template <>
struct A16Traits<A16Mode::GateUp> {
    static constexpr int kK          = kHidden;
    static constexpr int kScaleTiles = kHidden / 64;
    static constexpr int kRowBlocks  = kInter / (kA16BN / 2);
};

template <>
struct A16Traits<A16Mode::Down> {
    static constexpr int kK          = kInter;
    static constexpr int kScaleTiles = kInter / 64;
    static constexpr int kRowBlocks  = kHidden / kA16BN;
};

template <int Columns, int Depth>
struct A16Raw {
    __nv_bfloat16 activation[Depth][Columns * kA16BK];
    std::uint8_t codes[Depth][kA16BN * kA16BK / 2];
    std::uint8_t scales[Depth][kA16BN * 4];
};

template <int Columns>
struct A16Expanded : A16Raw<Columns, kA16Stages> {
    __nv_bfloat16 weight[kA16BN * kA16BK];
};

template <A16Mode Mode, int Columns>
__global__ __launch_bounds__(kA16Threads, 2) void a16_grouped_kernel(
    const __nv_bfloat16* __restrict__ activation, const int* __restrict__ packed_token,
    const int* __restrict__ offsets, Jobs jobs, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float* __restrict__ divisors,
    __nv_bfloat16* __restrict__ output) {
    static_assert(Columns == 16 || Columns == 32 || Columns == 64);
    // Each down warp reuses its register pairs across the entire
    // column tile. The 16-column tile already had this mapping.
    // Keep that and both gate sizes on the expansion path.
    constexpr bool fragments = NINFERNO_BUILD_ARCH >= 80 && Mode == A16Mode::Down && Columns >= 32;
    constexpr int depth      = fragments ? 3 : kA16Stages;
    constexpr int pending    = fragments ? depth - 1 : depth;
    constexpr int kMmaM      = fragments ? Columns / 16 : (Columns == 64 ? 2 : 1);
    constexpr int kMmaN      = fragments || Columns == 16 ? 2 : 4;
    constexpr int kRowWarps  = kA16BN / (kMmaN * 8);
    constexpr int kLoads     = Columns == 64 ? 2 : 1;
    using Traits             = A16Traits<Mode>;
    constexpr int kKTiles    = Traits::kK / kA16BK;
    using Storage = std::conditional_t<fragments, A16Raw<Columns, depth>, A16Expanded<Columns>>;
    __shared__ __align__(16) Storage shared;
    if (!jobs.live()) { return; }
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int warp_m      = warp >> (kRowWarps == 4 ? 2 : 3);
    const int warp_n      = warp & (kRowWarps - 1);
    const int expert      = jobs.expert();
    const int column_base = jobs.column_base();
    const int begin       = offsets[expert];
    const int active      = min(Columns, offsets[expert + 1] - begin - column_base);
    const int block_row   = static_cast<int>(blockIdx.x);

    // Weight row of a local row of the tile, in the stacked plane.
    auto weight_row = [&](int local) -> std::int64_t {
        if constexpr (Mode == A16Mode::GateUp) {
            const int within = block_row * (kA16BN / 2) + (local & (kA16BN / 2 - 1)) +
                               (local >= kA16BN / 2 ? kInter : 0);
            return static_cast<std::int64_t>(expert) * kGateUpRows + within;
        } else {
            return static_cast<std::int64_t>(expert) * kHidden + block_row * kA16BN + local;
        }
    };

    // Activation rows: up to two sixteen-byte chunks a thread, resolved once for the
    // whole job.
    const __nv_bfloat16* source_row[kLoads];
    int source_bytes[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int item   = tid + i * kA16Threads;
        const int column = item >> 3;
        const bool live  = column < active;
        const int packed = begin + column_base + (live ? column : 0);
        if constexpr (Mode == A16Mode::GateUp) {
            source_row[i] = activation + static_cast<std::int64_t>(packed_token[packed]) * kHidden;
        } else {
            source_row[i] = activation + static_cast<std::int64_t>(packed) * kInter;
        }
        source_bytes[i] = live ? 16 : 0;
    }

    auto stage = [&](int slot, int k_tile) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int item   = tid + i * kA16Threads;
            const int column = item >> 3;
            const int chunk  = item & 7;
            if (Columns >= 32 || item < Columns * 8)
                cp_async_zfill<16, Cache::cg>(
                    &shared.activation[slot][column * kA16BK + gemm_swz64(column, chunk * 8)],
                    source_row[i] + k_tile * kA16BK + chunk * 8, source_bytes[i]);
        }
        // Codes: 128 rows x 32 bytes, two 16-byte chunks a row.
        {
            const int row  = tid >> 1;
            const int half = tid & 1;
            cp_async<16, Cache::cg>(&shared.codes[slot][row * 32 + half * 16],
                                    codes + weight_row(row) * (Traits::kK / 2) + k_tile * 32 +
                                        half * 16);
        }
        // Scales: the four block scales of a row in this 64-column tile are four
        // adjacent bytes.
        if (tid < kA16BN) {
            const std::int64_t row = weight_row(tid);
            const std::int64_t at  = ((row >> 7) * Traits::kScaleTiles + k_tile) * 512 +
                                    (row & 31) * 16 + ((row & 127) >> 5) * 4;
            cp_async<4>(&shared.scales[slot][tid * 4], scales + at);
        }
    };

    auto decode = [&](int slot) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int item  = tid + i * kA16Threads;
            const int row   = item >> 3;
            const int chunk = item & 7;
            const std::uint32_t packed =
                *reinterpret_cast<const std::uint32_t*>(&shared.codes[slot][row * 32 + chunk * 4]);
            const float scale = decode_nvfp4_e4m3(shared.scales[slot][row * 4 + (chunk >> 1)]);
            float value[8];
            decode_e2m1x8(packed, value);
            const uint4 bits{pack_bf16x2(value[0] * scale, value[1] * scale),
                             pack_bf16x2(value[2] * scale, value[3] * scale),
                             pack_bf16x2(value[4] * scale, value[5] * scale),
                             pack_bf16x2(value[6] * scale, value[7] * scale)};
            if constexpr (!fragments)
                store_vec(&shared.weight[row * kA16BK + gemm_swz64(row, chunk * 8)], bits);
        }
    };

#pragma unroll
    for (int s = 0; s < pending; ++s) {
        stage(s, s);
        cp_commit();
    }

    float acc[kMmaM][kMmaN][4] = {};
    const int a_row            = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col            = (lane >> 4) << 3;
    const int b_row            = fragments ? lane / 4 : lane & 7;
    const int b_col            = fragments ? lane % 4 : ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
        const int slot = k_tile % depth;
        cp_wait<pending - 1>();
        __syncthreads();
        const int next = k_tile + pending;
        if constexpr (fragments) {
            // Every warp has released the previous slot.
            if (next < kKTiles) stage(next % depth, next);
            cp_commit();
        } else {
            decode(slot);
            __syncthreads();
        }
#pragma unroll
        for (int k16 = 0; k16 < kA16BK / 16; ++k16) {
            unsigned a[kMmaM][4];
#pragma unroll
            for (int m = 0; m < kMmaM; ++m) {
                const int row = warp_m * (kMmaM * 16) + m * 16 + a_row;
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                            smem_addr(&shared.activation[slot][row * kA16BK +
                                                               gemm_swz64(row, k16 * 16 + a_col)]));
            }
#pragma unroll
            for (int n = 0; n < kMmaN; ++n) {
                const int row = warp_n * (kMmaN * 8) + n * 8 + b_row;
                unsigned b[2];
                if constexpr (fragments) {
                    const float scale = decode_nvfp4_e4m3(shared.scales[slot][row * 4 + k16]);
                    const auto* bits  = &shared.codes[slot][row * 32 + k16 * 8 + b_col];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 pair = decode_nvfp4_e2m1x2(bits[4 * i]);
                        b[i]              = pack_bf16x2(pair.x * scale, pair.y * scale);
                    }
                } else {
                    ldmatrix_x2(
                        b[0], b[1],
                        smem_addr(
                            &shared.weight[row * kA16BK + gemm_swz64(row, k16 * 16 + b_col)]));
                }
#pragma unroll
                for (int m = 0; m < kMmaM; ++m) {
                    mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3], a[m][0],
                             a[m][1], a[m][2], a[m][3], b[0], b[1]);
                }
            }
        }
        if constexpr (!fragments) {
            __syncthreads();
            if (next < kKTiles) stage(slot, next);
            cp_commit();
        }
    }
    cp_wait<0>();
    __syncthreads();

    // Epilogue through shared memory: [Columns][128 rows] FP32 after the
    // divisor.
    static_assert(sizeof(Storage) >= Columns * (kA16BN + 4) * sizeof(float));
    auto* tile          = reinterpret_cast<float*>(&shared);
    constexpr int kPad  = kA16BN + 4;
    const float inverse = 1.0F / divisors[expert];
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
#pragma unroll
    for (int m = 0; m < kMmaM; ++m) {
#pragma unroll
        for (int n = 0; n < kMmaN; ++n) {
            const int column                    = warp_m * (kMmaM * 16) + m * 16 + gid;
            const int row                       = warp_n * (kMmaN * 8) + n * 8 + 2 * lid;
            tile[column * kPad + row]           = acc[m][n][0] * inverse;
            tile[column * kPad + row + 1]       = acc[m][n][1] * inverse;
            tile[(column + 8) * kPad + row]     = acc[m][n][2] * inverse;
            tile[(column + 8) * kPad + row + 1] = acc[m][n][3] * inverse;
        }
    }
    __syncthreads();
    if constexpr (Mode == A16Mode::GateUp) {
        // Columns x 64 products, eight a thread-task.
        for (int task = tid; task < Columns * (kA16BN / 2) / 8; task += kA16Threads) {
            const int column = task >> 3;
            const int j8     = (task & 7) * 8;
            if (column < active) {
                float product[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    product[i] = gelu_tanh(tile[column * kPad + j8 + i]) *
                                 tile[column * kPad + kA16BN / 2 + j8 + i];
                }
                const uint4 bits{
                    pack_bf16x2(product[0], product[1]), pack_bf16x2(product[2], product[3]),
                    pack_bf16x2(product[4], product[5]), pack_bf16x2(product[6], product[7])};
                const std::int64_t packed = begin + column_base + column;
                store_vec(output + packed * kInter + block_row * (kA16BN / 2) + j8, bits);
            }
        }
    } else {
        for (int task = tid; task < Columns * kA16BN / 8; task += kA16Threads) {
            const int column = task >> 4;
            const int r8     = (task & 15) * 8;
            if (column < active) {
                const float* value = tile + column * kPad + r8;
                const uint4 bits{pack_bf16x2(value[0], value[1]), pack_bf16x2(value[2], value[3]),
                                 pack_bf16x2(value[4], value[5]), pack_bf16x2(value[6], value[7])};
                const std::int64_t packed = begin + column_base + column;
                store_vec(output + packed * kHidden + block_row * kA16BN + r8, bits);
            }
        }
    }
}

// ---- reduction ----------------------------------------------------------------------------------
__global__ __launch_bounds__(kHidden /
                             8) void reduce_kernel(const __nv_bfloat16* __restrict__ expert_out,
                                                   const int* __restrict__ packed_index,
                                                   const float* __restrict__ route_weights,
                                                   __nv_bfloat16* __restrict__ out) {
    const int token = static_cast<int>(blockIdx.x);
    const int h     = static_cast<int>(threadIdx.x) * 8;
    float value[8]  = {};
#pragma unroll
    for (int rank = 0; rank < kTopK; ++rank) {
        const int assignment = token * kTopK + rank;
        const float weight   = route_weights[assignment];
        float y[8];
        bf16x8_to_float(
            load_vec<uint4>(expert_out +
                            static_cast<std::int64_t>(packed_index[assignment]) * kHidden + h),
            y);
#pragma unroll
        for (int i = 0; i < 8; ++i) { value[i] = fmaf(weight, y[i], value[i]); }
    }
    const uint4 packed{pack_bf16x2(value[0], value[1]), pack_bf16x2(value[2], value[3]),
                       pack_bf16x2(value[4], value[5]), pack_bf16x2(value[6], value[7])};
    store_vec(out + static_cast<std::int64_t>(token) * kHidden + h, packed);
}

// Eight assignments per token, 256-byte-aligned metadata planes.
// Every warp reads the same four packets. Each lane accumulates
// a disjoint range of output channels, in the original rank order.
constexpr int kGatherThreads = 128;
constexpr int kGatherLanes   = 4;
static_assert(kHidden % kGatherLanes == 0);

__global__ __launch_bounds__(kGatherThreads) void gather_ranked_kernel(
    const __nv_bfloat16* __restrict__ expert_out, const int* __restrict__ packed_index,
    const float* __restrict__ route_weights, __nv_bfloat16* __restrict__ out) {
    static_assert(kTopK == 8);
    const int token = blockIdx.x;
    const int h     = (blockIdx.y * kGatherThreads + threadIdx.x) * kGatherLanes;
    if (h >= kHidden) return;
    const auto p0         = load_vec<int4>(packed_index + token * 8);
    const auto p1         = load_vec<int4>(packed_index + token * 8 + 4);
    const auto w0         = load_vec<float4>(route_weights + token * 8);
    const auto w1         = load_vec<float4>(route_weights + token * 8 + 4);
    const int indices[]   = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const float weights[] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float v[kGatherLanes] = {};
#pragma unroll
    for (int r = 0; r < kTopK; r++) {
        const auto* row = expert_out + static_cast<std::int64_t>(indices[r]) * kHidden + h;
        const auto u    = load_vec<uint2>(row);
        const auto lo   = bf16x2_bits_to_float2(u.x);
        const auto hi   = bf16x2_bits_to_float2(u.y);
        v[0]            = fmaf(weights[r], lo.x, v[0]);
        v[1]            = fmaf(weights[r], lo.y, v[1]);
        v[2]            = fmaf(weights[r], hi.x, v[2]);
        v[3]            = fmaf(weights[r], hi.y, v[3]);
    }
    auto* dst = out + static_cast<std::int64_t>(token) * kHidden + h;
    store_vec(dst, make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3])));
}

// The ordinary CTA owns all 2816 channels. Use 512-channel
// strips only while at least half the SMs have no work.
bool gather_strips(int tokens) { return tokens <= device_class().sms / 2; }

void launch_reduction(int tokens, const __nv_bfloat16* expert_out, const int* packed_index,
                      const float* route_weights, __nv_bfloat16* out, cudaStream_t stream) {
    if (gather_strips(tokens)) {
        constexpr int per = kGatherLanes * kGatherThreads;
        const dim3 grid(tokens, (kHidden + per - 1) / per);
        gather_ranked_kernel<<<grid, kGatherThreads, 0, stream>>>(expert_out, packed_index,
                                                                  route_weights, out);
    } else {
        reduce_kernel<<<tokens, kHidden / 8, 0, stream>>>(expert_out, packed_index, route_weights,
                                                          out);
    }
    CUDA_CHECK(cudaGetLastError());
}

const std::uint8_t* codes_of(const Weight& weight) {
    return static_cast<const std::uint8_t*>(weight.qdata);
}

const std::uint8_t* scales_of(const Weight& weight) {
    return static_cast<const std::uint8_t*>(weight.scales);
}

const float* divisors_of(const Weight& weight) {
    return static_cast<const float*>(weight.weight_divisors);
}

void launch_slice(const __nv_bfloat16* router_input, const __nv_bfloat16* expert_input,
                  const Gemma4MoeWeights& weights, float eps, __nv_bfloat16* out, int tokens,
                  const PrefillWorkspace& ws, PrefillOptions options, cudaStream_t stream) {
    auto* router_dot         = static_cast<float*>(ws.router_dot.data);
    auto* router_square      = static_cast<float*>(ws.router_square.data);
    auto* ids                = static_cast<int*>(ws.selection.ids.data);
    auto* route_weights      = static_cast<float*>(ws.selection.weights.data);
    auto* local_rank         = static_cast<int*>(ws.local_rank.data);
    auto* tile_counts        = static_cast<int*>(ws.tile_counts.data);
    auto* offsets            = static_cast<int*>(ws.offsets.data);
    auto* job_experts        = static_cast<int*>(ws.job_experts.data);
    auto* job_columns        = static_cast<int*>(ws.job_columns.data);
    auto* job_count          = static_cast<int*>(ws.job_count.data);
    auto* packed_index       = static_cast<int*>(ws.packed_index.data);
    auto* packed_token       = static_cast<int*>(ws.packed_token.data);
    auto* packed_expert      = static_cast<int*>(ws.packed_expert.data);
    auto* expert_out         = static_cast<__nv_bfloat16*>(ws.expert_out.data);
    const auto* expert_scale = static_cast<const float*>(weights.expert_scale.data);

    const int assignments = tokens * kTopK;
    const int route_tiles = (tokens + kRouteTile - 1) / kRouteTile;
    const int jobs_bound  = max_route_jobs(assignments);

    const int splits = router_splits(RouterKind::Mma, tokens);
    launch_router_mma(router_input, tokens, weights, router_dot, router_square, splits, stream);
    select_count_kernel<<<route_tiles, kRouteTile * 32, 0, stream>>>(
        RouterPartials{router_dot, router_square, splits, tokens}, eps, expert_scale, tokens, ids,
        route_weights, local_rank, tile_counts);
    CUDA_CHECK(cudaGetLastError());
    if (route_tiles <= 32) {
        // Two assignments per thread through 16 tiles. For 32, use four pairs per
        // thread to leave headroom for the larger scan.
        const auto pack = [&]<int Tiles>() {
            constexpr int threads = Tiles == 16 ? 512 : 256;
            scan_scatter_kernel<Tiles, threads><<<1, threads, 0, stream>>>(
                tile_counts, route_tiles, offsets, job_experts, job_columns, job_count, ids,
                local_rank, assignments, packed_index, packed_token, packed_expert);
        };
        if (route_tiles <= 8) {
            pack.template operator()<8>();
        } else if (route_tiles <= 16) {
            pack.template operator()<16>();
        } else {
            pack.template operator()<32>();
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        // A CTA takes a second assignment per thread only when
        // eight-tile blocks would reread the counts over 32 times.
        const auto pack = [&]<int Tiles>() {
            constexpr int threads = 512;
            const int blocks      = (route_tiles + Tiles - 1) / Tiles;
            tile_prefix<Tiles, threads><<<blocks, threads, 0, stream>>>(
                tile_counts, route_tiles, offsets, job_experts, job_columns, job_count, ids,
                local_rank, assignments, packed_index, packed_token, packed_expert);
        };
        if (route_tiles <= 32 * 8) {
            pack.template operator()<8>();
        } else {
            pack.template operator()<16>();
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const Jobs jobs{job_experts, job_columns, job_count};
    if (options.route == Route::PrefillA16) {
        auto* middle = static_cast<__nv_bfloat16*>(ws.middle.data);
        // A token's top-eight experts are distinct. Hence a job has at
        // most min(tokens, kJobColumns) columns even under full overlap.
        const auto launch = [&]<int Columns>() {
            // At least one full CTA of input copies for the longer K walk.
            constexpr int gate_columns = Columns < 32 ? 32 : Columns;
            a16_grouped_kernel<A16Mode::GateUp, gate_columns>
                <<<dim3(A16Traits<A16Mode::GateUp>::kRowBlocks, jobs_bound), kA16Threads, 0,
                   stream>>>(expert_input, packed_token, offsets, jobs, codes_of(weights.gate_up),
                             scales_of(weights.gate_up), divisors_of(weights.gate_up), middle);
            CUDA_CHECK(cudaGetLastError());
            a16_grouped_kernel<A16Mode::Down, Columns>
                <<<dim3(A16Traits<A16Mode::Down>::kRowBlocks, jobs_bound), kA16Threads, 0,
                   stream>>>(middle, packed_token, offsets, jobs, codes_of(weights.down),
                             scales_of(weights.down), divisors_of(weights.down), expert_out);
            CUDA_CHECK(cudaGetLastError());
        };
        if (tokens <= 16)
            launch.template operator()<16>();
        else if (tokens <= 32)
            launch.template operator()<32>();
        else
            launch.template operator()<kJobColumns>();
    }
#ifdef NINFERNO_WITHOUT_NVFP4
    else {
        throw std::logic_error("gemma4_moe: the A4 prefill tier needs the NVFP4 MMA (sm_120a)");
    }
#else
    else {
        auto* input_codes          = static_cast<std::uint8_t*>(ws.input_codes.data);
        auto* input_scales         = static_cast<std::uint8_t*>(ws.input_scales.data);
        auto* middle_codes         = static_cast<std::uint8_t*>(ws.middle.data);
        auto* middle_scale         = static_cast<std::uint8_t*>(ws.middle_scales.data);
        const auto* gate_up_inputs = static_cast<const float*>(weights.gate_up_input_divisors.data);
        const auto* down_inputs    = static_cast<const float*>(weights.down_input_divisors.data);
        const bool per_token       = options.input == A4Input::PerToken;
        auto* token_divisor        = static_cast<float*>(ws.token_divisor.data);
        if (per_token) {
            quantize_per_token_kernel<<<tokens, kQuantizeTokenThreads, 0, stream>>>(
                expert_input, input_codes, input_scales, token_divisor);
        } else {
            const int tasks = assignments * (kHidden / 16);
            quantize_per_expert_kernel<<<(tasks + kExpertPackThreads - 1) / kExpertPackThreads,
                                         kExpertPackThreads, 0, stream>>>(
                expert_input, packed_token, packed_expert, gate_up_inputs, assignments, input_codes,
                input_scales);
        }
        CUDA_CHECK(cudaGetLastError());

        const Nvfp4A4Plane input{input_codes, input_scales};
        const GateUpEpilogue gate_epilogue{divisors_of(weights.gate_up),
                                           gate_up_inputs,
                                           per_token ? token_divisor : nullptr,
                                           packed_token,
                                           offsets,
                                           jobs};
        const GateUpA4Output gate_output{middle_codes, middle_scale, offsets, down_inputs, jobs};
        const auto gate_up = [&](auto tag) {
            using Schedule          = typename decltype(tag)::type;
            constexpr int kPairRows = Schedule::kBlockRows / 2;
            using Rows              = GateUpRows<kPairRows>;
            static_assert(Schedule::kBlockTokens == kJobColumns && kInter % kPairRows == 0);
            const dim3 grid(kInter / kPairRows, jobs_bound);
            if (per_token) {
                launch_nvfp4_a4_mma_geometry<Schedule, GateUpGeometry>(
                    grid, input, codes_of(weights.gate_up), scales_of(weights.gate_up), assignments,
                    1.0F, gate_epilogue, gate_output, Rows{jobs},
                    GatheredTokens{packed_token, offsets, jobs}, GateUpRaster{jobs}, stream);
            } else {
                launch_nvfp4_a4_mma_geometry<Schedule, GateUpGeometry>(
                    grid, input, codes_of(weights.gate_up), scales_of(weights.gate_up), assignments,
                    1.0F, gate_epilogue, gate_output, Rows{jobs}, PackedTokens{offsets, jobs},
                    GateUpRaster{jobs}, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        };
        const Nvfp4A4Plane middle{middle_codes, middle_scale};
        const auto down = [&](auto tag) {
            using Schedule = typename decltype(tag)::type;
            static_assert(Schedule::kBlockTokens == kJobColumns &&
                          kHidden % Schedule::kBlockRows == 0);
            const dim3 grid(kHidden / Schedule::kBlockRows, jobs_bound);
            launch_nvfp4_a4_mma_geometry<Schedule, DownGeometry>(
                grid, middle, codes_of(weights.down), scales_of(weights.down), assignments, 1.0F,
                DownEpilogue{divisors_of(weights.down), down_inputs, jobs},
                DownOutput{expert_out, offsets, jobs}, Nvfp4IdentityRows{},
                PackedTokens{offsets, jobs}, DownRaster<Schedule::kBlockRows>{jobs}, stream);
            CUDA_CHECK(cudaGetLastError());
        };
        if (options.narrow) {
            gate_up(ScheduleTag<A4GateUpNarrowSchedule>{});
            down(ScheduleTag<A4DownNarrowSchedule>{});
        } else {
            gate_up(ScheduleTag<A4GateUpSchedule>{});
            down(ScheduleTag<A4DownSchedule>{});
        }
    }
#endif

    launch_reduction(tokens, expert_out, packed_index, route_weights, out, stream);
}

} // namespace

void launch_router_mma(const void* x, std::int32_t tokens, const Gemma4MoeWeights& weights,
                       float* dot, float* square, std::int32_t splits, cudaStream_t stream) {
    if (splits < 1 || kRouterKTiles % splits != 0) {
        throw std::logic_error("gemma4_moe router: the K split must divide the k-tiles");
    }
    const auto kernel = router_pipeline(tokens, splits, device_class().sms)
                            ? router_mma_kernel<true>
                            : router_mma_kernel<false>;
    kernel<<<dim3((tokens + kRouterBM - 1) / kRouterBM, kExperts / kRouterBN, splits),
             kRouterThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                          static_cast<const __nv_bfloat16*>(weights.router.qdata),
                                          static_cast<const float*>(weights.router_scale.data), dot,
                                          square, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prefill(const Tensor& router_input, const Tensor& expert_input,
                    const Gemma4MoeWeights& weights, float eps, Tensor& out,
                    const PrefillWorkspace& workspace, std::int32_t capacity,
                    PrefillOptions options, cudaStream_t stream) {
    const std::int32_t tokens = router_input.ne[1];
    for (std::int32_t token0 = 0; token0 < tokens; token0 += capacity) {
        const std::int32_t slice = std::min(capacity, tokens - token0);
        launch_slice(static_cast<const __nv_bfloat16*>(router_input.data) +
                         static_cast<std::int64_t>(token0) * kHidden,
                     static_cast<const __nv_bfloat16*>(expert_input.data) +
                         static_cast<std::int64_t>(token0) * kHidden,
                     weights, eps,
                     static_cast<__nv_bfloat16*>(out.data) +
                         static_cast<std::int64_t>(token0) * kHidden,
                     slice, workspace, options, stream);
    }
}

} // namespace ninferno::ops::detail::gemma4
