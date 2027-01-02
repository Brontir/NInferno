#include "shared.h"
#include "ops/qwen4_qsa/row_attention.cuh"
#include "ops/kv_cache/append/kernel.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/math.h"

namespace ninferno::ops::detail::qsa {
constexpr float kInvSqrtDim    = 0.08838834764831845F; // 1 / sqrt(128)
constexpr int kMaxCommitLayers = 16;

struct CacheView {
    __nv_bfloat16* pooled;
    const std::int32_t* tables;
    __nv_bfloat16* tail_keys;
    std::int32_t* tail_positions;
    int table_stride;
};

__device__ __forceinline__ const std::int32_t* table_of(const CacheView& cache, int table_row) {
    return cache.tables + static_cast<std::int64_t>(table_row) * cache.table_stride;
}

__device__ __forceinline__ std::int64_t pooled_row(const std::int32_t* table, int pool) {
    return (static_cast<std::int64_t>(table[pool / kPagePools]) * kPagePools + pool % kPagePools) *
           kDim;
}

struct RopeFrequencies {
    double inverse[kQwen4QsaRotaryDim / 2]; // theta^(-2i/64), formed on the host in FP64
};

// Lane i holds the NeoX pair (i, i+32). Reduce the phase before converting to FP32.
__device__ __forceinline__ void qsa_phase(int position, const RopeFrequencies& freq, int lane,
                                          float& s, float& c) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double angle      = static_cast<double>(position) * freq.inverse[lane];
    const double reduced    = fma(-rint(angle * (1.0 / kTwoPi)), kTwoPi, angle);
    sincosf(static_cast<float>(reduced), &s, &c);
}
// Sum of one value per thread over a 128-thread block; every thread gets the total.
__device__ __forceinline__ float block128_sum(float x, float* scratch) {
    x              = warp_sum(x);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

// Grid (W + ceil(W / 4), B), 128 threads. Items below W are rows (the four query heads), the
// others the pools this call completes, in order. Serves the joint calls of a large grid.
__global__ void __launch_bounds__(128)
    qsa_prepare_kernel(const __nv_bfloat16* __restrict__ index_q,
                       const __nv_bfloat16* __restrict__ index_k, const float* __restrict__ q_norm,
                       const float* __restrict__ k_norm, float eps, RopeFrequencies freq,
                       RowsView rows, CacheView cache, float* __restrict__ query) {
    __shared__ float sums[kHeads][4], high[kHeads][32];
    __shared__ float upper[32];
    __shared__ float scratch[4];
    const int tid = threadIdx.x, item = blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width]; // L_b
    if (item < width) {
        float* out = query + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        if (item >= live) {
            for (int h = 0; h < kHeads; ++h) out[h * kDim + tid] = 0.0F;
            return;
        }
        const __nv_bfloat16* in =
            index_q + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        float s, c;
        if (tid < 32) {
            const int axis = rows.axes == 3 ? tid % 3 : 0;
            qsa_phase(rope_position(rows, item, b, axis), freq, tid, s, c);
        }
        const float w = q_norm[tid];
        float v[kHeads];
        for (int h = 0; h < kHeads; ++h) v[h] = __bfloat162float(in[h * kDim + tid]);
        // The four heads' sums of squares in one reduction.
        float sq[kHeads];
        for (int h = 0; h < kHeads; ++h) sq[h] = warp_sum(v[h] * v[h]);
        if ((tid & 31) == 0)
            for (int h = 0; h < kHeads; ++h) sums[h][tid >> 5] = sq[h];
        __syncthreads();
        float total[kHeads];
        for (int h = 0; h < kHeads; ++h)
            total[h] = sums[h][0] + sums[h][1] + sums[h][2] + sums[h][3];
        // Separate scratch keeps the totals intact. Exchange only the upper rotary
        // half and issue the untouched columns directly from registers.
        for (int h = 0; h < kHeads; ++h) {
            v[h] = v[h] * (1.0F / sqrtf(total[h] / kDim + eps)) * w;
            if (tid >= 64) out[h * kDim + tid] = v[h];
            if (tid >= 32 && tid < 64) high[h][tid - 32] = v[h];
        }
        __syncthreads();
        if (tid < 32) {
            for (int h = 0; h < kHeads; ++h) {
                const float hi           = high[h][tid];
                out[h * kDim + tid]      = v[h] * c - hi * s;
                out[h * kDim + tid + 32] = fmaf(v[h], s, hi * c);
            }
        }
        return;
    }
    // Pool j = floor(L / 4) + (item - W) completes in this call when 4j + 3 < L + live.
    const int pool = first / kPool + (item - width);
    const int last = pool * kPool + kPool - 1;
    if (last >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum           = 0.0F;
    for (int m = 0; m < kPool; ++m) {
        const int rank = pool * kPool + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
        sum += __bfloat162float(key[tid]);
    }
    const float mean    = sum * (1.0F / kPool);
    const int head_rank = pool * kPool;
    float s, c;
    if (tid < 32) {
        const int axis     = rows.axes == 3 ? tid % 3 : 0;
        const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                               : rope_position(rows, head_rank - first, b, axis);
        qsa_phase(position, freq, tid, s, c);
    }
    const float total = block128_sum(mean * mean, scratch);
    const float value = mean * (1.0F / sqrtf(total / kDim + eps)) * k_norm[tid];
    auto* out         = cache.pooled + pooled_row(table_of(cache, table_row), pool);
    if (tid >= 64) out[tid] = __float2bfloat16_rn(value);
    if (tid >= 32 && tid < 64) upper[tid - 32] = value;
    __syncthreads();
    if (tid < 32) {
        const float hi = upper[tid];
        out[tid]       = __float2bfloat16_rn(value * c - hi * s);
        out[tid + 32]  = __float2bfloat16_rn(hi * c + value * s);
    }
}

// Each lane owns columns lane + 32*j. Form the same four XOR trees and add
// their lane zeros in order, as in the original four-warp reduction.
__device__ __forceinline__ void normalize_index(float (&v)[4], const float* norm, float eps,
                                                int lane) {
    float weight[4], square[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) weight[j] = norm[j * 32 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) square[j] = warp_sum(v[j] * v[j]);
    const float sum   = square[0] + square[1] + square[2] + square[3];
    const float total = __shfl_sync(0xffffffffu, sum, 0);
    const float scale = 1.0F / sqrtf(total / kDim + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * scale * weight[j];
}

struct JointPoolRow {
    RowsView rows;
    int first;
};

struct JointPoolArgs {
    JointPoolRow row[8];
};

__device__ __forceinline__ void qsa_write_pool(const __nv_bfloat16* index_k, const float* k_norm,
                                               float eps, const RopeFrequencies& freq,
                                               RowsView rows, CacheView cache, int b, int live,
                                               int block) {
    const int width = rows.width, lane = threadIdx.x & 31, axis = rows.axes == 3 ? lane % 3 : 0;
    const int first     = rows.positions[b * width];
    const int pool      = first / kPool + block;
    const int head_rank = pool * kPool;
    if (head_rank + kPool - 1 >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum[4]        = {};
#pragma unroll
    for (int m = 0; m < kPool; ++m) {
        const int rank = head_rank + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += __bfloat162float(key[j * 32 + lane]);
    }
    const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                           : rope_position(rows, head_rank - first, b, axis);
    float s, c;
    qsa_phase(position, freq, lane, s, c);
    auto* out = cache.pooled + pooled_row(table_of(cache, table_row), pool);
#pragma unroll
    for (float& x : sum) x *= 1.0F / kPool;
    normalize_index(sum, k_norm, eps, lane);
    out[lane] = __float2bfloat16_rn(sum[0] * c - sum[1] * s);
    // Keep the original contraction: round the high product before the add.
    out[32 + lane] = __float2bfloat16_rn(fmaf(sum[0], s, __fmul_rn(sum[1], c)));
    out[64 + lane] = __float2bfloat16_rn(sum[2]);
    out[96 + lane] = __float2bfloat16_rn(sum[3]);
}

template <int Warps>
__global__ void qsa_joint_pools_kernel(const __nv_bfloat16* index_k, const float* k_norm, float eps,
                                       RopeFrequencies freq, CacheView cache,
                                       const __grid_constant__ JointPoolArgs args) {
    const auto& row = args.row[blockIdx.y];
    const int pool  = blockIdx.x * Warps + threadIdx.x / 32;
    if (pool > (row.rows.width - 1) / kPool) return;
    qsa_write_pool(index_k + row.first * kDim, k_norm, eps, freq, row.rows, cache, 0,
                   row.rows.width, pool);
}

constexpr int kPrepareThreads = 32 * kHeads;
static_assert(kDim == 128 && kQwen4QsaRotaryDim == 64);

struct AllPoolsCache : CacheView {
    SelectionView selection;
};

// The grid starts with ceil(width / kPool) pool items. Even with kPool - 1
// retained keys, no call can complete more pools. The queries follow.
// One warp per head. Warp zero shares the phase with the other heads.
// Pool-only calls launch a single warp per block and skip the query items.
// If given a selection too, each warp writes one row of the mask.
// Group packs the pool prefix of a large joint grid into four warps per CTA.
template <bool Group = false, class View = CacheView>
__global__ void __launch_bounds__(kPrepareThreads)
    qsa_prepare_warp_kernel(const __nv_bfloat16* __restrict__ index_q,
                            const __nv_bfloat16* __restrict__ index_k,
                            const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                            float eps, RopeFrequencies freq, RowsView rows, View cache,
                            float* __restrict__ query) {
    const int width = rows.width, b = blockIdx.y, live = live_rows(rows, b);
    const int block = static_cast<int>(blockIdx.x);
    const int pools = 1 + (width - 1) / kPool;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int axis = rows.axes == 3 ? lane % 3 : 0;
    const int groups = Group ? 1 + (pools - 1) / 4 : pools;
    if constexpr (requires { cache.selection; }) {
        // Four independent row masks per pool block. Warp zero still
        // produces the pooled key below, in the original order.
        static_assert(!Group && kPool == kHeads);
        const auto sel = cache.selection;
        const int item = block * kPool + h;
        if (item < width && lane < sel.words) {
            const int blocks     = item < live ? (rows.positions[b * width] + item) / kPool + 1 : 0;
            const int n          = min(32, max(0, blocks - 32 * lane));
            const auto word      = (std::int64_t(b) * width + item) * sel.words + lane;
            sel.row_blocks[word] = n == 32 ? 0xffffffffU : (1U << n) - 1U;
        }
    } else if (block >= groups) {
        const int item    = block - groups;
        const auto row    = static_cast<std::int64_t>(b) * width + item;
        const auto offset = (row * kHeads + h) * kDim;
        if (item >= live) {
#pragma unroll
            for (int j = 0; j < 4; ++j) query[offset + j * 32 + lane] = 0.0F;
            return;
        }
        __shared__ float sine[32], cosine[32];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(index_q[offset + j * 32 + lane]);
        if (h == 0) {
            float s, c;
            qsa_phase(rope_position(rows, item, b, axis), freq, lane, s, c);
            sine[lane]   = s;
            cosine[lane] = c;
        }
        normalize_index(v, q_norm, eps, lane);
        query[offset + 64 + lane] = v[2];
        query[offset + 96 + lane] = v[3];
        __syncthreads();
        const float s = sine[lane], c = cosine[lane];
        query[offset + lane]      = v[0] * c - v[1] * s;
        query[offset + 32 + lane] = fmaf(v[0], s, v[1] * c);
        return;
    }
    // A warp can read all four keys of a completed pool directly in
    // rank order. Its first ranks may still belong to the previous call.
    if (Group ? block * 4 + h >= pools : h != 0) return;
    qsa_write_pool(index_k, k_norm, eps, freq, rows, cache, b, live, Group ? block * 4 + h : block);
}

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
inline constexpr int kScorePools = 64; // pools a step

#    if NINFERNO_BUILD_ARCH < 90
// One warp stages and scores exactly one pooled-key page.
// The query pairs are already in the MMA column order.
__global__ void __launch_bounds__(64)
    qsa_decode_page_kernel(const float* __restrict__ query, RowsView rows, CacheView cache,
                           SelectionView sel) {
    constexpr int Warps = 2;
    static_assert(kPagePools == 16 && kDim == 128 && kHeads == 4);
    __shared__ __align__(16) uint4 ks[Warps][16][16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, b = blockIdx.z, gid = lane >> 2,
              lid = lane & 3;
    const int i0 = sel.row0, first = rows.positions[b * rows.width];
    const int here = min(live_rows(rows, b), i0 + sel.score_rows) - i0;
    const int from = (blockIdx.x * Warps + warp) * 16, end = (first + i0 + here) / kPool;
    if (here <= 0 || end <= kTopPools || from >= end) return;
    const auto* table = table_of(cache, rows.table_rows[b]);
    const auto* page  = cache.pooled + pooled_row(table, from);
    const auto* q     = query + ((static_cast<std::int64_t>(b) * rows.width + i0) * kHeads +
                             min(gid, here * kHeads - 1)) *
                                kDim;
#        pragma unroll
    for (int i = 0; i < 8; i++) {
        const int key = 2 * i + (lane >> 4), c = lane & 15;
        cp_async<16>(&ks[warp][key][c ^ (key & 7)], page + min(key, end - 1 - from) * kDim + c * 8);
    }
    cp_commit();
    unsigned x[16];
#        pragma unroll
    for (int i = 0; i < 16; ++i) {
        const auto a    = load_vec<float2>(q + i * 8 + 2 * lid);
        const auto pair = __floats2bfloat162_rn(a.x, a.y);
        x[i]            = load_vec<unsigned>(&pair);
    }
    cp_wait<0>();
    __syncwarp();
    const int in = lane & 7, matrix = lane >> 3;
    float c[4]{};
#        pragma unroll
    for (int k = 0; k < 8; ++k) {
        unsigned a[4];
        const int key = 8 * (matrix & 1) + in;
        ldmatrix_x4(a[0], a[1], a[2], a[3],
                    smem_addr(&ks[warp][key][(k * 2 + (matrix >> 1)) ^ in]));
        mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], x[2 * k], x[2 * k + 1]);
    }
    const auto pair = [](float a, float b) {
        a = fmaxf(a, 0.f);
        b = fmaxf(b, 0.f);
        return fmaf(a, kInvSqrtDim, __fmul_rn(b, kInvSqrtDim));
    };
    const float x0 = pair(c[0], c[1]), x1 = pair(c[2], c[3]);
    const float value = (lid & 1 ? x1 : x0) + __shfl_xor_sync(0xffffffffU, lid & 1 ? x0 : x1, 1);
    const int r = lid >> 1, j = from + gid + 8 * (lid & 1);
    if (r < here && j < end)
        sel.scores[(static_cast<std::int64_t>(b) * sel.score_rows + r) * sel.pools + j] =
            j < (first + i0 + r + 1) / kPool ? value : -INFINITY;
}

#    endif

// The scores on tensor cores: pooled keys and queries in BF16, FP32 sums over the 128 values in
// one order, so a score's bytes follow its row and pool alone. Grid (ceil(blocks / (64 Steps)),
// ceil(W / R), B): a CTA scores R rows against Steps tiles of 64 pools, one tile ahead in flight;
// a warp takes 16 pools of a tile. The keys are the MMA's rows, two rows' four heads its columns.
template <int R, bool Split = false, bool Slab = false>
__global__ void __launch_bounds__(kScorePools * 2)
    qsa_score_kernel(const float* __restrict__ query, RowsView rows, CacheView cache,
                     SelectionView sel, int steps) {
    static_assert(R % 2 == 0);
    // The short launches always take one step. Each warp scores exactly
    // one physical page, so it can also stage that page with one lookup.
#    if NINFERNO_BUILD_ARCH == 120
    constexpr bool single = R <= 8;
#    else
    constexpr bool single = false;
#    endif
    static_assert(kPagePools == 16 && kDim == 128);
    if constexpr (single) steps = 1;
    __shared__ __align__(16) uint4 qs[R * kHeads][kDim / 8],
        ks[single ? 1 : 2][kScorePools][kDim / 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.z;
    const int in = lane & 7, matrix = lane >> 3, gid = lane >> 2, lid = lane & 3;
    const int i0 = sel.row0 + blockIdx.y * R, first = rows.positions[b * rows.width];
#    if NINFERNO_BUILD_ARCH == 120
    const int stop = min(live_rows(rows, b), sel.row0 + sel.score_rows);
    const int here = min(R, stop - i0);
    // Keep the original tile's score footprint even across the all-pools boundary.
    const int visible = (first + (Split ? stop : i0 + here)) / kPool;
#    else
    const int here    = min(R, min(live_rows(rows, b), sel.row0 + sel.score_rows) - i0);
    const int visible = (first + i0 + here) / kPool; // by the tile's last live row
#    endif
    int j0            = blockIdx.x * steps * kScorePools;
    // Up to 512 pools every one is selected.
    if (here <= 0 || visible <= kTopPools || j0 >= visible) return;
    const int end             = min(visible, j0 + steps * kScorePools);
    const std::int32_t* table = table_of(cache, rows.table_rows[b]);
    // The rows of an ldmatrix fragment on the eight 16-byte columns of the banks.
    // Eight steps of four pages fit in one warp. Clamp the table
    // addresses even for lanes outside a partial final stage.
    int page_base = 0;
    if constexpr (Slab) page_base = table[min(j0 / kPagePools + lane, (end - 1) / kPagePools)];
    const int initial = j0;
    const auto issue  = [&](int stage, int from) {
        if constexpr (Slab) {
            const int first_pool = from + warp * kPagePools;
            // A trailing warp may have no live pools. Keep the table access
            // inside the live prefix and finish the page with its last key.
            const int physical =
                __shfl_sync(0xffffffffU, page_base, (first_pool - initial) / kPagePools);
            const auto* page =
                cache.pooled + static_cast<std::int64_t>(physical) * kPagePools * kDim;
            const int last = max(0, end - 1 - first_pool);
#    pragma unroll
            for (int i = 0; i < kPagePools / 2; ++i) {
                const int p = 2 * i + (lane >> 4), c = lane & 15;
                cp_async<16>(&ks[stage][warp * kPagePools + p][c ^ (p & 7)],
                             page + min(p, last) * kDim + c * 8);
            }
        } else {
            for (int e = tid; e < kScorePools * (kDim / 8); e += kScorePools * 2) {
                const int p = e / (kDim / 8), c = e % (kDim / 8);
                cp_async<16>(&ks[stage][p][c ^ (p & 7)],
                             cache.pooled + pooled_row(table, min(from + p, end - 1)) + c * 8);
            }
        }
    };
    if constexpr (single) {
        const int from = j0 + warp * kPagePools;
        // A trailing warp may have no live pools. Keep the table access
        // inside the live prefix and finish the page with its last key.
        const auto* page = cache.pooled + pooled_row(table, min(from, end - 1) & ~(kPagePools - 1));
        const int last   = max(0, end - 1 - from);
#    pragma unroll
        for (int i = 0; i < kPagePools / 2; ++i) {
            const int p = 2 * i + (lane >> 4), c = lane & 15;
            cp_async<16>(&ks[0][warp * kPagePools + p][c ^ (p & 7)],
                         page + min(p, last) * kDim + c * 8);
        }
        cp_commit();
    } else {
        issue(0, j0);
        cp_commit();
        if (j0 + kScorePools < end) issue(1, j0 + kScorePools);
        cp_commit();
    }
    const float* q = query + (static_cast<std::int64_t>(b) * rows.width + i0) * kHeads * kDim;
    for (int e = tid; e < R * kHeads * (kDim / 8); e += kScorePools * 2) {
        const int h = e / (kDim / 8), c = e % (kDim / 8);
        const bool live = h < here * kHeads;
        const float4 lo = live ? load_vec<float4>(q + e * 8) : float4{},
                     hi = live ? load_vec<float4>(q + e * 8 + 4) : float4{};
        const __nv_bfloat162 v[4]{
            __floats2bfloat162_rn(lo.x, lo.y), __floats2bfloat162_rn(lo.z, lo.w),
            __floats2bfloat162_rn(hi.x, hi.y), __floats2bfloat162_rn(hi.z, hi.w)};
        qs[h][c ^ (h & 7)] = make_uint4(load_vec<unsigned>(v), load_vec<unsigned>(v + 1),
                                        load_vec<unsigned>(v + 2), load_vec<unsigned>(v + 3));
    }
    for (int stage = 0; j0 < end; j0 += kScorePools, stage ^= 1) {
        cp_wait<single ? 0 : 1>();
        __syncthreads();
        float acc[R / 2][4]{};
#    pragma unroll
        for (int k = 0; k < kDim / 16; ++k) {
            unsigned a[4], x[2];
            const int key = warp * 16 + (matrix & 1) * 8 + in;
            ldmatrix_x4(a[0], a[1], a[2], a[3],
                        smem_addr(&ks[stage][key][(k * 2 + (matrix >> 1)) ^ in]));
#    pragma unroll
            for (int n = 0; n < R / 2; ++n) {
                ldmatrix_x2(x[0], x[1], smem_addr(&qs[n * 8 + in][(k * 2 + (matrix & 1)) ^ in]));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a[0], a[1], a[2], a[3], x[0],
                         x[1]);
            }
        }
        // Two lanes hold a row's four heads for pools gid and gid + 8, and store one each.
        const int j = j0 + warp * 16 + gid + (lid & 1) * 8;
#    pragma unroll
        for (int n = 0; n < R / 2; ++n) {
            const auto part = [](float dot0, float dot1) {
                // Splitting the original eight-row tile must preserve its contraction.
                // The two-row kernel can round the other product first on sm_120.
                if constexpr (Split)
                    return fmaf(fmaxf(dot0, 0.0F), kInvSqrtDim,
                                __fmul_rn(fmaxf(dot1, 0.0F), kInvSqrtDim));
                return fmaxf(dot0, 0.0F) * kInvSqrtDim + fmaxf(dot1, 0.0F) * kInvSqrtDim;
            };
            const float near = part(acc[n][0], acc[n][1]), far = part(acc[n][2], acc[n][3]);
            const float own = lid & 1 ? far : near;
            const float s   = own + __shfl_xor_sync(0xffffffffU, lid & 1 ? near : far, 1);
            const int r = n * 2 + (lid >> 1), rank = first + i0 + r;
            if (r < here && j < end)
                sel.scores[(static_cast<std::int64_t>(b) * sel.score_rows + i0 - sel.row0 + r) *
                               sel.pools +
                           j] = j < (rank + 1) / kPool ? s : -INFINITY;
        }
        if constexpr (single) break;
        __syncthreads();
        if (j0 + 2 * kScorePools < end) issue(stage, j0 + 2 * kScorePools);
        cp_commit();
    }
}

#endif
constexpr int kSelectThreads = 1024;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kRadixBins     = 4096;

// The CTA has exactly 32 warps. Each warp scans the same vector of 32 warp totals.
// The callers separate successive uses of warp_totals with a block barrier.
template <bool RegisterRows = false>
__device__ __forceinline__ int block_inclusive_scan(int x, int* warp_totals, int& total) {
    static_assert(kSelectWarps == 32);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int y = __shfl_up_sync(0xffffffffU, x, d);
        if (lane >= d) x += y;
    }
    if (lane == 31) warp_totals[warp] = x;
    __syncthreads();
    int t = warp_totals[lane];
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (RegisterRows) {
        total = __reduce_add_sync(0xffffffffU, t);
        return x + __reduce_add_sync(0xffffffffU, lane < warp ? t : 0);
    } else
#endif
    {
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(0xffffffffU, t, d);
            if (lane >= d) t += y;
        }
        total            = __shfl_sync(0xffffffffU, t, 31);
        const int before = __shfl_sync(0xffffffffU, t, (warp + 31) & 31);
        return x + (warp ? before : 0);
    }
}

// Adjacent bins form a single vector load per thread. Only the owner of the
// boundary inspects individual counts. If there are fewer votes than k the
// caller handles zero scores without reading result.
template <bool RegisterRows>
__device__ __forceinline__ int find_bin(const int* hist, int bins, int k, int* warp_totals,
                                        int* result) {
    const int tid = threadIdx.x;
    if (bins == 256) {
        if (tid < 32) {
            const int top   = bins - 8 * tid;
            const int4 a    = *reinterpret_cast<const int4*>(hist + top - 8);
            const int4 b    = *reinterpret_cast<const int4*>(hist + top - 4);
            const int local = (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
            int incl        = local;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int y = __shfl_up_sync(0xffffffffU, incl, d);
                if (tid >= d) incl += y;
            }
            int above = incl - local;
            if (above < k && k <= incl) {
                for (int e = 1; e <= 8; ++e) {
                    const int c = hist[top - e];
                    if (above + c >= k) {
                        result[0] = top - e;
                        result[1] = k - above;
                        result[2] = c;
                        break;
                    }
                    above += c;
                }
            }
        }
        __syncthreads();
        return 0; // No vote total is needed after the first digit.
    }
    const int per = bins / kSelectThreads;
    const int top = bins - tid * per;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (RegisterRows) {
        int4 v;
        if (per == 4) {
            v = *reinterpret_cast<const int4*>(hist + top - 4);
        } else {
            const int2 z = *reinterpret_cast<const int2*>(hist + top - 2);
            v            = make_int4(0, 0, z.x, z.y);
        }
        const int local = (v.x + v.y) + (v.z + v.w);
        // Only the warp containing the requested rank needs its lane prefixes.
        const int lane = tid & 31, warp = tid >> 5;
        const int group = __reduce_add_sync(0xffffffffU, local);
        if (lane == 0) warp_totals[warp] = group;
        __syncthreads();
        const int votes  = warp_totals[lane];
        const int before = __reduce_add_sync(0xffffffffU, lane < warp ? votes : 0);
        const int total  = __reduce_add_sync(0xffffffffU, votes);
        if (before < k && k <= before + group) {
            int incl = local;
#    pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int y = __shfl_up_sync(0xffffffffU, incl, d);
                if (lane >= d) incl += y;
            }
            const int above = before + incl - local;
            if (above < k && k <= before + incl) {
                // Counts run from high to low as w, z, y, x.
                // A two-bin load always resolves in the first pair.
                int rem        = k - above;
                const bool low = rem > v.w + v.z;
                rem -= low ? v.w + v.z : 0;
                const int hi_count = low ? v.y : v.w;
                const int lo_count = low ? v.x : v.z;
                const bool tail    = rem > hi_count;
                result[0]          = top - 1 - int(tail) - 2 * int(low);
                result[1]          = rem - (tail ? hi_count : 0);
                result[2]          = tail ? lo_count : hi_count;
            }
        }
        __syncthreads();
        return total;
    }
#endif
    int local = 0;
    if (per == 4) {
        const int4 v = *reinterpret_cast<const int4*>(hist + top - 4);
        local        = (v.x + v.y) + (v.z + v.w);
    } else if (per == 2) {
        const int2 v = *reinterpret_cast<const int2*>(hist + top - 2);
        local        = v.x + v.y;
    } else if (top > 0) {
        local = hist[top - 1];
    }
    int total        = 0;
    const int inclus = block_inclusive_scan(local, warp_totals, total);
    int above        = inclus - local;
    if (above < k && k <= inclus) {
        for (int e = 1; e <= per; ++e) {
            const int c = hist[top - e];
            if (above + c >= k) {
                result[0] = top - e;
                result[1] = k - above;
                result[2] = c;
                break;
            }
            above += c;
        }
    }
    __syncthreads();
    return total;
}

// The histogram is dead. Use its first 1024 words to hold the equality bitmap
// for one chunk of 32768 keys. bits already holds the strict winners.
template <bool RegisterRows>
__device__ __forceinline__ int fill_equal(unsigned* bits, const unsigned* equal, int words, int k,
                                          int* warp_totals) {
    const int tid = threadIdx.x, lane = tid & 31;
    __syncthreads();
    const unsigned mask = tid < words ? equal[tid] : 0U;
    const int count     = __popc(mask);
    int total           = 0;
    const int end       = block_inclusive_scan<RegisterRows>(count, warp_totals, total);
    const int take      = k - (end - count);
    unsigned selected   = take >= count ? mask : 0U;
    // At most one word needs clipping. Its warp ranks that word's bits in parallel.
    const bool split      = take > 0 && take < count;
    const unsigned owners = __ballot_sync(0xffffffffU, split);
    if (owners) {
        const int owner     = __ffs(owners) - 1;
        const unsigned word = __shfl_sync(0xffffffffU, mask, owner);
        const int need      = __shfl_sync(0xffffffffU, take, owner);
        const int before    = __popc(word & ((1U << lane) - 1U));
        const unsigned kept = __ballot_sync(0xffffffffU, before < need);
        if (split) selected = mask & kept;
    }
    if (tid < words) bits[tid] |= selected;
    return k - total;
}

// Scores are finite and >= 0 for visible pools (+0 for none positive), so their bits order them.
__device__ __forceinline__ unsigned score_key(float s) { return __float_as_uint(s); }

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
// A 4,096-pool sector owns 128 words of the still-unpublished mask.
// Fold a partial final sector into the preceding one. The filter keeps
// every score in the boundary bin, so the exact step still resolves ties.
constexpr int kSectorPools = 4096;
constexpr int kFilterBins  = kSectorPools / 32;
constexpr int kListStart   = 128;

__device__ __forceinline__ int score_bin(float score) {
    // Four mantissa bits in the middle eight binades. Saturated tails
    // cost extra candidates, never a reversal of score order.
    return min(kFilterBins - 1, max(0, int(score_key(score) >> 19) - 125 * 16));
}

struct FilterRow {
    const float* score;
    unsigned* mask;
    int count;
};

__device__ __forceinline__ FilterRow filter_row(RowsView rows, SelectionView sel) {
    const int row = sel.row0 + blockIdx.y, b = blockIdx.z;
    const int end = row < live_rows(rows, b) ? rows.positions[b * rows.width] + row + 1 : 0;
    return {sel.scores + (std::int64_t(b) * sel.score_rows + blockIdx.y) * sel.pools,
            sel.row_blocks + (std::int64_t(b) * rows.width + row) * sel.words, end / kPool};
}

__global__ void qsa_sector_votes(RowsView rows, SelectionView sel) {
    const auto row = filter_row(rows, sel);
    if (row.count <= kTopPools) return;
    constexpr int warps = 8;
    __shared__ unsigned votes[warps][kFilterBins];
    const int sector = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int first = sector * kSectorPools;
    const int stop  = sector + 1 == gridDim.x ? row.count : min(row.count, first + kSectorPools);
#    pragma unroll
    for (int j = lane; j < kFilterBins; j += 32) votes[warp][j] = 0;
    __syncwarp();
    for (int j = first + tid; j < stop; j += warps * 32)
        atomicAdd(&votes[warp][score_bin(__ldcg(row.score + j))], 1U);
    __syncthreads();
    if (tid < kFilterBins) {
        unsigned sum = 0;
#    pragma unroll
        for (int w = 0; w < warps; w++) sum += votes[w][tid];
        row.mask[sector * kFilterBins + tid] = sum;
    }
}

__global__ void qsa_sector_boundary(RowsView rows, SelectionView sel, int sectors) {
    const auto row = filter_row(rows, sel);
    if (row.count <= kTopPools) return;
    constexpr int warps = 8;
    __shared__ int totals[4], cut, size, counts[64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n = 0;
    if (tid < kFilterBins) {
        const int bucket = kFilterBins - 1 - tid;
        for (int g = 0; g < sectors; g++) n += row.mask[g * kFilterBins + bucket];
        int sum = __reduce_add_sync(0xffffffffU, n);
        if (!lane) totals[warp] = sum;
    }
    __syncthreads();
    if (tid < kFilterBins) {
        int end = n;
#    pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            int x = __shfl_up_sync(0xffffffffU, end, d);
            if (lane >= d) end += x;
        }
#    pragma unroll
        for (int w = 0; w < 4; ++w)
            if (w < warp) end += totals[w];
        if (end >= kTopPools && end - n < kTopPools) {
            cut  = kFilterBins - 1 - tid;
            size = end;
        }
    }
    __syncthreads();
    if (size > kSelectThreads) {
        if (!tid) row.mask[0] = 0;
        return;
    }
    for (int g = warp; g < sectors; g += warps) {
        int own = 0;
#    pragma unroll
        for (int i = lane; i < kFilterBins; i += 32)
            if (i >= cut) own += row.mask[g * kFilterBins + i];
        const int sum = __reduce_add_sync(0xffffffffU, own);
        if (!lane) counts[g] = sum;
    }
    __syncthreads();
    if (!tid) {
        row.mask[0] = size;
        row.mask[1] = cut;
    }
    if (tid < sectors) {
        int base = 0;
        for (int i = 0; i < tid; ++i) base += counts[i];
        row.mask[2 + tid] = base;
    }
}

__global__ void qsa_sector_gather(RowsView rows, SelectionView sel) {
    const auto row = filter_row(rows, sel);
    if (row.count <= kTopPools || !row.mask[0]) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cut = row.mask[1], sector = blockIdx.x;
    const int first = sector * kSectorPools;
    const int stop  = sector + 1 == gridDim.x ? row.count : min(row.count, first + kSectorPools);
    int base        = row.mask[2 + sector];
    __shared__ int counts[kSelectWarps];
    for (int k = first; k < stop; k += kSelectThreads) {
        const int i         = k + tid;
        const bool take     = i < stop && score_bin(__ldcg(row.score + i)) >= cut;
        const unsigned mask = __ballot_sync(0xffffffffU, take);
        if (!lane) counts[warp] = __popc(mask);
        __syncthreads();
        const int n     = counts[lane];
        const int prior = __reduce_add_sync(0xffffffffU, lane < warp ? n : 0);
        const int rank  = prior + __popc(mask & ((1U << lane) - 1));
        if (take) row.mask[kListStart + base + rank] = i;
        base += __reduce_add_sync(0xffffffffU, n);
        __syncthreads();
    }
}

#endif
// One CTA selects one row. The register capacity bounds the number of keys held by
// a thread. Larger rows use the streaming path when the capacity is exhausted.
// Ties are resolved in pool order, even when the equality bitmap needs several chunks.
template <int kHeld, bool TieBallots = false, bool RegisterRows = (kHeld < 16)>
__global__ void __launch_bounds__(kSelectThreads)
    qsa_select_kernel(RowsView rows, SelectionView sel) {
    extern __shared__ __align__(16) unsigned char select_smem[];
    auto* hist = reinterpret_cast<int*>(select_smem);
    auto* bits = reinterpret_cast<std::uint32_t*>(hist + kRadixBins);
    __shared__ int warp_totals[kSelectWarps];
    __shared__ int found[3];
    const int tid = threadIdx.x, i = sel.row0 + blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width];
    std::uint32_t* row_out =
        sel.row_blocks + (static_cast<std::int64_t>(b) * width + i) * sel.words;
    const int end = i < live ? first + i + 1 : 0;
    int nv        = end / kPool;
    if (nv <= kTopPools) {
        const int visible = nv + (end % kPool != 0);
        for (int w = tid; w < sel.words; w += kSelectThreads) {
            const int count = min(32, max(0, visible - w * 32));
            row_out[w]      = count == 32 ? 0xffffffffU : (1U << count) - 1U;
        }
        return;
    }
    const float* s =
        sel.scores + (static_cast<std::int64_t>(b) * sel.score_rows + i - sel.row0) * sel.pools;
    // A one-register specialization without a register-only envelope
    // consumes a candidate list or streams all keys when it did not fit.
    constexpr bool Filtered = kHeld == 1 && !TieBallots && !RegisterRows;
    bool filtered           = false;
    int ordinal             = tid;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (Filtered) {
        static_assert(kHeld == 1 && !RegisterRows);
        const int candidates = row_out[0];
        if (candidates) {
            filtered = true;
            nv       = candidates;
            if (tid < nv) ordinal = row_out[kListStart + tid];
        }
    }
#endif
    // Up to three radix passes (12, 11, 8 bits) find T, the 512th largest key, and how many
    // of the keys equal to T the selection takes. Up to kHeld keys per thread, the row's
    // keys stay in registers, loaded once for the passes.
    // A register-only launch is bounded by the selection's full capacity.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    const bool held = RegisterRows || nv <= kSelectThreads * kHeld;
#else
    const bool held = nv <= kSelectThreads * kHeld;
#endif
    unsigned keys[kHeld];
    if (held) {
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j = e * kSelectThreads + tid;
            keys[e]     = j < nv ? score_key(__ldcg(s + (Filtered ? ordinal : j))) : 0U;
        }
    }
    unsigned prefix = 0;
    int k           = kTopPools;
    int equal_total = 0;
    // Scores are >= 0: bit 31 is clear. 12 bits of exponent and mantissa first, so the
    // scores (a few binades) spread over many bins and the shared atomics rarely collide.
    constexpr int kShift[3] = {19, 8, 0};
    constexpr int kBits[3]  = {12, 11, 8};
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int bins = 1 << kBits[pass];
        for (int e = tid; e < bins; e += kSelectThreads) hist[e] = 0;
        __syncthreads();
        const unsigned high_mask = pass == 0 ? 0U : ~0U << (kShift[pass] + kBits[pass]);
        const auto count         = [&](int j, unsigned key) {
            if (j < nv && (pass != 0 || key != 0) && (key & high_mask) == prefix)
                atomicAdd(&hist[(key >> kShift[pass]) & (bins - 1)], 1);
        };
        if (held) {
#pragma unroll
            for (int e = 0; e < kHeld; ++e) {
                if (e * kSelectThreads >= nv) break;
                count(e * kSelectThreads + tid, keys[e]);
            }
        } else {
            // Separate loads from their dependent votes. The last stripe
            // is predicated like the register-resident version.
            for (int base = 0; base < nv; base += 4 * kSelectThreads) {
                unsigned tile[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int j = base + r * kSelectThreads + tid;
                    tile[r]     = j < nv ? score_key(__ldcg(s + j)) : 0U;
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) count(base + r * kSelectThreads + tid, tile[r]);
            }
        }
        __syncthreads();
        const int votes = find_bin<RegisterRows>(hist, bins, k, warp_totals, found);
        if (pass == 0 && votes <= kTopPools) {
            // Exactly k positives means that even subnormals win. Otherwise
            // the zero bucket fills the remaining places in pool order.
            prefix      = votes == kTopPools ? 1U : 0U;
            k           = kTopPools - votes;
            equal_total = votes == kTopPools ? 0 : nv - votes;
            break;
        }
        prefix |= static_cast<unsigned>(found[0]) << kShift[pass];
        k           = found[1];
        equal_total = found[2];
        // The next pass clears only hist. Its barriers precede reuse of found.
        // When the boundary bucket is exhausted its lower bound suffices.
        if (k == equal_total) break;
    }
    if (held && k == equal_total) {
        // Every key equal to T is taken: the selection is the keys >= T, in any order.
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j         = e * kSelectThreads + tid;
            const unsigned word = __ballot_sync(0xffffffffU, j < nv && keys[e] >= prefix);
            if ((tid & 31) == 0 && j < nv) bits[j >> 5] = word;
        }
    } else if (k == equal_total) {
        // A long row spills out of the register tile. A warp re-reads one consecutive
        // word of pools, with no first pass to count ties and no per-pool atomics.
        const int lane = tid & 31;
        for (int base = tid - lane; base < nv; base += kSelectThreads) {
            const int j         = base + lane;
            const bool take     = j < nv && score_key(__ldcg(s + j)) >= prefix;
            const unsigned word = __ballot_sync(0xffffffffU, take);
            if (lane == 0) bits[base >> 5] = word;
        }
    } else if (TieBallots && held) {
        // In the small kernels each warp contributes one word per
        // register. Resolve ties in increasing word and lane order.
        const int lane     = tid & 31;
        const int warp     = tid >> 5;
        const unsigned eq0 = __ballot_sync(0xffffffffU, tid < nv && keys[0] == prefix);
        unsigned eq1       = 0;
        if constexpr (kHeld == 2) {
            eq1 = __ballot_sync(0xffffffffU, tid + kSelectThreads < nv && keys[1] == prefix);
        }
        // Two independent counts. Neither can exceed 1024.
        if (lane == 31) warp_totals[warp] = __popc(eq0) | (__popc(eq1) << 16);
        __syncthreads();
        int incl = warp_totals[lane];
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(0xffffffffU, incl, d);
            if (lane >= d) incl += y;
        }
        int prior = __shfl_sync(0xffffffffU, incl, (warp + 31) & 31);
        if (warp == 0) prior = 0;
        const int all = __shfl_sync(0xffffffffU, incl, 31);
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j     = e * kSelectThreads + tid;
            const int base  = e == 0 ? prior & 65535 : (all & 65535) + (prior >> 16);
            const int local = __popc((e == 0 ? eq0 : eq1) & ((1U << lane) - 1));
            const bool take =
                j < nv && (keys[e] > prefix || (keys[e] == prefix && base + local < k));
            const unsigned word = __ballot_sync(0xffffffffU, take);
            if (lane == 0 && j < nv) bits[j >> 5] = word;
        }
    } else {
        auto* equal     = reinterpret_cast<unsigned*>(hist);
        const int lane  = tid & 31;
        const int warp  = tid >> 5;
        const int words = (nv + 31) >> 5;
        const auto mark = [&](int w, int j, unsigned key, unsigned* dst) {
            const unsigned gt = __ballot_sync(0xffffffffU, j < nv && key > prefix);
            const unsigned eq = __ballot_sync(0xffffffffU, j < nv && key == prefix);
            if (lane == 0) {
                dst[w]   = gt;
                equal[w] = eq;
            }
        };
        if (held) {
            static_assert(kHeld <= 32);
#pragma unroll
            for (int e = 0; e < kHeld; ++e) {
                const int w = e * kSelectWarps + warp;
                if (w < words) mark(w, e * kSelectThreads + tid, keys[e], bits);
            }
            fill_equal<RegisterRows>(bits, equal, words, k, warp_totals);
        } else {
            for (int base = 0; base < words; base += kSelectThreads) {
                const int len = min(kSelectThreads, words - base);
                for (int w = warp; w < len; w += kSelectWarps) {
                    const int j = (base + w) * 32 + lane;
                    mark(w, j, j < nv ? score_key(__ldcg(s + j)) : 0U, bits + base);
                }
                k = fill_equal<RegisterRows>(bits + base, equal, len, k, warp_totals);
                __syncthreads();
            }
        }
    }
    if constexpr (Filtered) {
        if (filtered) {
            const int tail = end / kPool;
            for (int w = tid; w < sel.words; w += kSelectThreads)
                row_out[w] = end % kPool && w == (tail >> 5) ? 1U << (tail & 31) : 0U;
            __syncthreads();
            if (tid < nv && (bits[tid >> 5] & (1U << (tid & 31))))
                atomicOr(row_out + (ordinal >> 5), 1U << (ordinal & 31));
            return;
        }
    }
    // Every visible word has one writer. Publish the unfinished pool and the
    // invisible tail here rather than initializing and correcting shared bits.
    __syncthreads();
    for (int w = tid; w < sel.words; w += kSelectThreads) {
        unsigned word = w * 32 < nv ? bits[w] : 0U;
        if (end % kPool != 0 && w == (nv >> 5)) word |= 1U << (nv & 31);
        row_out[w] = word;
    }
}


}
using namespace ninferno::ops;
using namespace ninferno::ops::detail::qsa;

void test(int w,int pools,int profile) {
    const int keys=4*pools, words=pools/32+1, pages=(pools+16)/16;
    vector<int>positions(w), table(pages), order(pools);
    std::iota(positions.begin(),positions.end(),keys-w);
    std::iota(table.begin(),table.end(),0);
    std::shuffle(table.begin(),table.end(),gen);
    vector<float> q(w*512),base(128);
    vector<bf>k(pages*16*128);
    std::normal_distribution<float>nd(0.f,1.f);
    auto normalize=[&](auto* x, int n) {
        float s=0;for(int i=0;i<n;++i)s+=x[i]*x[i];
        float inv=1/sqrtf(s/n+1e-6f);
        for(int i=0;i<n;++i)x[i]*=inv;
    };
    for(int h=0;h<w*4;++h) {
        for(int j=0;j<128;++j)q[h*128+j]=nd(gen);
        normalize(q.data()+h*128,128);
    }
    for(float& x:base)x=nd(gen);
    for(int t=0;t<pages*16;++t) {
        float v[128];
        for(int j=0;j<128;++j)v[j]=nd(gen)+(profile==2?10.f*base[j]:0.f);
        normalize(v,128);
        for(int j=0;j<128;++j)k[t*128+j]=__float2bfloat16_rn(v[j]*(profile==1?0.02f:1.f));
    }
    Buf<int>P(positions),T(table),Tr(vector<int>{0});Buf<bf>K(k);Buf<float>Q(q),F(w*pools),G(w*pools);
    Buf<unsigned>A(w*words),B(w*words);
    RowsView rv{P.p,nullptr,nullptr,Tr.p,w,1,1};
    CacheView cv{K.p,T.p,nullptr,nullptr,pages};
    SelectionView x{F.p,A.p,pools,pools+1,words,w},y=x;y.row_blocks=B.p;y.scores=G.p;
    int sh=(kRadixBins+words)*4,n=pools/kSectorPools,tiles=(pools+64)/64;
    auto score=[&](cudaStream_t s,SelectionView sel){
        if(w<=2)qsa_score_kernel<2><<<tiles,128,0,s>>>(Q.p,rv,cv,sel,1);
        else if(w<=4)qsa_score_kernel<4,true><<<tiles,128,0,s>>>(Q.p,rv,cv,sel,1);
        else qsa_score_kernel<8><<<tiles,128,0,s>>>(Q.p,rv,cv,sel,1);
    };
    auto old=[&](cudaStream_t s){qsa_select_kernel<16><<<dim3(w,1),1024,sh,s>>>(rv,x);};
    auto now=[&](cudaStream_t s){
        qsa_sector_votes<<<dim3(n,w),256,0,s>>>(rv,y);
        qsa_sector_boundary<<<dim3(1,w),256,0,s>>>(rv,y,n);
        qsa_sector_gather<<<dim3(n,w),1024,0,s>>>(rv,y);
        qsa_select_kernel<1,false,false><<<dim3(w,1),1024,sh,s>>>(rv,y);
    };
    auto left=[&](cudaStream_t s){score(s,x);old(s);};
    auto right=[&](cudaStream_t s){score(s,y);now(s);};
    left(nullptr);ok(cudaGetLastError());right(nullptr);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
    auto f=F.get(),g=G.get();
    vector<unsigned>ref(w*words);
    int shortcut=0;
    for(int i=0;i<w;++i){
        auto* p=f.data()+i*pools;
        int end=positions[i]+1, nv=end/4;
        check(!memcmp(p,g.data()+i*pools,nv*4),"score");
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+512,order.begin()+nv,[&](int a,int b){return p[a]==p[b]?a<b:p[a]>p[b];});
        auto bin=[&](float x){unsigned u;memcpy(&u,&x,4);return std::clamp(int(u>>19)-125*16,0,127);};
        int cut=bin(p[order[511]]);
        shortcut+=std::count_if(p,p+nv,[&](float x){return bin(x)>=cut;})<=1024;
        auto bit=[&](int j){ref[words*i+j/32]|=1U<<(j%32);};
        for(int j=0;j<512;j++)bit(order[j]);if(end%4)bit(nv);
    }
    string info=to_string(w)+","+to_string(keys)+","+to_string(profile)+","+to_string(shortcut);
    check(A.get()==ref,"old "+info);check(B.get()==ref,"new "+info);
    bench(old,now,info+",selector",1);bench(left,right,info+",chain",1);
}
int main(int argc,char**argv){
    init(argc,argv);
    puts("width,keys,profile,shortcut,scope,mode,before_us,after_us,ratio,samples");
    for(int pools:{65536,98304,131072})for(int w:{1,4,8})for(int profile:{0,1,2})test(w,pools,profile);
}
