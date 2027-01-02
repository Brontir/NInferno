// ninferno::ops - DeepSeek sparse attention as Mistral 5 runs it (ninferno/ops/dsa.h, #1608): the
// indexer's keys, each query column's top-k key set, multi-query attention over that set.
#include "ninferno/ops/dsa.h"

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/dsa/select_split.h"
#include "ops/kernel/layer_norm.cuh"
#include "ops/softmax_attention/gemma4/fp8_row.cuh"
#include "ops/softmax_attention/gemma4/kv_address.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninferno::ops {
namespace detail::dsa {
namespace {

constexpr int kDim            = kDsaIndexDim;
constexpr int kSelectThreads  = kDsaChunkStep;
constexpr int kAttnDim        = 256;
constexpr int kAttnThreads    = 128;           // four warps: a quarter of the keys, then of D
constexpr int kAttnMaxHeads   = 16;            // the query heads: one m16 tile
constexpr int kAttnTile       = 32;            // keys a tile
constexpr int kAttnStride     = kAttnDim + 8;  // BF16 a staged row: 132 words, conflict-free
constexpr int kAttnPStride    = kAttnTile + 8; // BF16 a row of P: 20 words, conflict-free
constexpr std::size_t kBudget = std::size_t{128} << 20; // the scores a tile of columns holds

[[noreturn]] void fail(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string(op) + ": " + what);
}

// The index cache as a one-head KV layer (kv_address.h computes every row address).
Gemma4KvLayer as_layer(const DsaIndexCache& c) {
    Gemma4KvLayer l;
    l.k            = c.keys;
    l.v            = c.keys;
    l.block_tables = c.block_tables;
    l.rows         = c.rows;
    l.stored       = c.stored;
    return l;
}

__device__ __forceinline__ const __nv_bfloat16*
row_at(const __nv_bfloat16* base, const Gemma4KvAddress& a, int binding, int p, int dim) {
    return base + gemma4_kv_plane_offset(a, binding) +
           static_cast<std::int64_t>(gemma4_kv_slot(a, binding, p)) * dim;
}

// ---- keys -------------------------------------------------------------------------------------

struct QueryNorm {
    const __nv_bfloat16* input;
    const __nv_bfloat16* weight;
    const __nv_bfloat16* bias;
    __nv_bfloat16* out;
    int dimension;
};

template <bool Joint = false, int Values = 0>
__global__ __launch_bounds__(Joint ? 256 : kDim) void index_keys_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys,
    QueryNorm query = {}) {
    if constexpr (Joint) {
        if (blockIdx.y != 0) {
            if constexpr (Values == 0) {
                layer_norm_row<256>(query.input, query.weight, query.bias, query.out,
                                    query.dimension, gridDim.x, eps);
            } else {
                // try_dsa_prepare_index checks H % 128 == 0 and H <= 8192.
                layer_norm_bounded_row<256, Values, true>(query.input, query.weight, query.out,
                                                          query.dimension, eps, query.bias);
            }
            return;
        }
    }
    __shared__ float scratch[kDim / 32];
    const int t = blockIdx.x, d = threadIdx.x;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    // A joint grid uses 256 threads per block. The upper half still
    // participates in every barrier, but owns no key channel.
    const bool active = d < kDim;
    const float x =
        active ? __bfloat162float(k_raw[static_cast<std::int64_t>(t) * kDim + d]) : 0.0F;
    const auto total = [&](float v) {
        v = warp_sum(v);
        __syncthreads();
        if (active && (d & 31) == 0) scratch[d >> 5] = v;
        __syncthreads();
        return scratch[0] + scratch[1] + scratch[2] + scratch[3];
    };
    const float mean = total(x) / kDim;
    const float diff = x - mean;
    const float var  = total(diff * diff) / kDim;
    if (!active) return;
    const float y =
        diff * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
    row[d] = __float2bfloat16(y);
}

// A warp owns four consecutive D32 slices. Each butterfly and the order of its
// four partial sums match the block reduction above. No cross-warp scratch.
template <bool Quarters>
__global__ __launch_bounds__(128) void index_keys_warp_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys, int tokens) {
    const int t = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= tokens) return;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    // Each XOR butterfly duplicates the partials. After the first
    // step each half can finish two of the four independent stripes.
    const auto total = [&](float a, float b, float c, float d) {
        if constexpr (!Quarters) { return warp_sum(a) + warp_sum(b) + warp_sum(c) + warp_sum(d); }
        const auto step = [](float x, int bit) {
            return x + __shfl_xor_sync(kFullWarpMask, x, bit);
        };
        a        = step(a, 16);
        b        = step(b, 16);
        c        = step(c, 16);
        d        = step(d, 16);
        float lo = step(lane < 16 ? a : c, 8);
        float hi = step(lane < 16 ? b : d, 8);
        float v  = (lane & 8) ? hi : lo;
        v        = step(v, 4);
        v        = step(v, 2);
        v        = step(v, 1);
        return __shfl_sync(kFullWarpMask, v, 0) + __shfl_sync(kFullWarpMask, v, 8) +
               __shfl_sync(kFullWarpMask, v, 16) + __shfl_sync(kFullWarpMask, v, 24);
    };
    float x[4], m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto offset = static_cast<std::int64_t>(t) * kDim + i * 32 + lane;
        x[i]              = __bfloat162float(k_raw[offset]);
        m[i]              = x[i];
    }
    const float mean = total(m[0], m[1], m[2], m[3]) / kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] -= mean;
        m[i] = x[i] * x[i];
    }
    const float var    = total(m[0], m[1], m[2], m[3]) / kDim;
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        const float y =
            x[i] * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        row[d] = __float2bfloat16(y);
    }
}

// ---- selection --------------------------------------------------------------------------------

// A float's order as an unsigned key: larger floats, larger keys.
__device__ __forceinline__ std::uint32_t order_key(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
}

// Exclusive scan of two packed predicates per thread. The fields count up to 1024 each.
__device__ __forceinline__ int block_exclusive_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(kSelectThreads == 1024);
    constexpr unsigned full = 0xffffffffU;
    const unsigned gt       = __ballot_sync(full, v >> 16);
    const unsigned eq       = __ballot_sync(full, v & 1);
    const unsigned lower    = (1U << lane) - 1;
    const int prefix        = (__popc(gt & lower) << 16) + __popc(eq & lower);
    __syncthreads(); // All warps have consumed the previous tile.
    if (lane == 0) warp_sums[warp] = (__popc(gt) << 16) + __popc(eq);
    __syncthreads();
    const int n = warp_sums[lane];
    *total      = __reduce_add_sync(full, n);
    return prefix + __reduce_add_sync(full, lane < warp ? n : 0);
#else
    int x = v;
#    pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kSelectThreads / 32 ? warp_sums[lane] : 0;
#    pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFU, w, o);
            if (lane >= o) w += y;
        }
        warp_sums[lane] = w; // inclusive
    }
    __syncthreads();
    const int before = warp == 0 ? 0 : warp_sums[warp - 1];
    *total           = warp_sums[kSelectThreads / 32 - 1];
    return before + x - v;
#endif
}

// Scores of a tile of columns: a block takes kScoreKeys keys of one batch row and kScoreColumns of
// its columns, the keys staged once in shared memory (rows padded to a 65-word stride, so a warp's
// 32 keys sit in 32 banks), a warp a column, a lane a key. Columns that see at most top_k keys
// keep every key and are not scored. The tile is `rows` rows of `row_columns` columns from
// column0 (whole rows, or a part of one row); the score of column t, key s sits at
// scores[(t - column0) * stride + s].
constexpr int kScoreKeys    = 32;
constexpr int kScoreColumns = 8;
constexpr int kKeyStride    = kDim + 2; // BF16 values a staged key row

__global__ __launch_bounds__(kScoreKeys* kScoreColumns) void score_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* head_weights, float weight_scale, int heads,
    const std::int32_t* positions, int width, int column0, int row_columns, int groups,
    Gemma4KvAddress a, const __nv_bfloat16* keys, int top_k, float* scores, int stride) {
    __shared__ float sq[kScoreColumns][kDsaMaxIndexHeads][kDim];
    __shared__ float sw[kScoreColumns][kDsaMaxIndexHeads];
    __shared__ __align__(16) __nv_bfloat16 sk[kScoreKeys * kKeyStride];
    __shared__ int s_n[kScoreColumns];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = blockIdx.y / groups, g = blockIdx.y % groups;
    const int first = column0 + r * width + g * kScoreColumns; // the group's first column
    const int cols  = min(kScoreColumns, row_columns - g * kScoreColumns);
    const int s0    = blockIdx.x * kScoreKeys;
    if (tid < kScoreColumns) {
        int n = 0;
        if (tid < cols) {
            n = positions[first + tid] + 1;
            if (n <= top_k) n = 0; // keeps every key: no scores
        }
        s_n[tid] = n;
    }
    __syncthreads();
    int reach = 0;
#pragma unroll
    for (int c = 0; c < kScoreColumns; ++c) reach = max(reach, s_n[c]);
    if (s0 >= reach) return;
    const int b       = first / width;
    const int binding = gemma4_kv_binding(a, b);
    // Stage the keys (8 values a thread a step) and the queries.
    for (int i = tid; i < kScoreKeys * (kDim / 8); i += blockDim.x) {
        const int row = i / (kDim / 8), part = i % (kDim / 8);
        uint4 packed = make_uint4(0, 0, 0, 0);
        if (s0 + row < reach) {
            packed = *reinterpret_cast<const uint4*>(row_at(keys, a, binding, s0 + row, kDim) +
                                                     part * 8);
        }
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(&packed);
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(sk + row * kKeyStride + part * 8);
#pragma unroll
        for (int e = 0; e < 4; ++e) dst[e] = src[e];
    }
    for (int i = tid; i < cols * heads * kDim; i += blockDim.x) {
        const int c = i / (heads * kDim), rest = i % (heads * kDim);
        sq[c][rest / kDim][rest % kDim] =
            __bfloat162float(q[static_cast<std::int64_t>(first + c) * heads * kDim + rest]);
    }
    if (tid < cols * heads) {
        const int c = tid / heads, h = tid % heads;
        sw[c][h] = weight_scale *
                   __bfloat162float(head_weights[static_cast<std::int64_t>(first + c) * heads + h]);
    }
    __syncthreads();
    const int c = warp, s = s0 + lane;
    if (c >= cols || s >= s_n[c]) return;
    const __nv_bfloat162* key = reinterpret_cast<const __nv_bfloat162*>(sk + lane * kKeyStride);
    float score               = 0.0F;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.0F;
#pragma unroll 16
        for (int d = 0; d < kDim / 2; ++d) {
            const float2 kv = __bfloat1622float2(key[d]);
            dot             = fmaf(sq[c][h][2 * d], kv.x, dot);
            dot             = fmaf(sq[c][h][2 * d + 1], kv.y, dot);
        }
        score = fmaf(sw[c][h], fmaxf(dot, 0.0F), score);
    }
    scores[static_cast<std::int64_t>(first + c - column0) * stride + s] = score;
}

// Score a panel of 16 x RowTiles query rows: a warp takes 16 rows, and the four
// warps share the 64 keys of a tile where the rows take one or two of them.
// Reuse the queries for Tiles groups of 64 keys. All schedules keep the same
// MMA and head reduction order.
constexpr int kMmaRows     = 64;
constexpr int kMmaKeys     = 64;
constexpr int kMmaKeyTiles = 8;
constexpr int kMmaStride   = kDim + 8; // BF16 values a staged row: 68 words, conflict-free reads

template <int FixedHeads, int RowTiles, int Tiles = kMmaKeyTiles, bool StagePair = false>
__global__ __launch_bounds__(128) void score_mma_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* head_weights, float weight_scale, int head_count,
    const std::int32_t* positions, int width, int column0, int row_columns, int groups,
    Gemma4KvAddress a, const __nv_bfloat16* keys, int top_k, float* scores, int stride) {
    const int heads    = FixedHeads ? FixedHeads : head_count;
    constexpr int Rows = 16 * RowTiles;
    constexpr int Keys = kMmaKeys * RowTiles / 4; // of a warp
    // A partitioned query panel is shorter than a key page. Use
    // a full page here when the panel becomes the other key buffer.
    constexpr bool Pipeline = NINFERNO_HAS_CP_ASYNC && (FixedHeads == 4 || FixedHeads == 8) &&
                              (RowTiles == 4 || StagePair);
    __shared__ __align__(16) __nv_bfloat16 sa[(Pipeline ? kMmaKeys : Rows) * kMmaStride];
    __shared__ __align__(16) __nv_bfloat16 sb[kMmaKeys * kMmaStride];
    __shared__ float sw[kMmaRows];
    __shared__ int s_n[kMmaRows];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int per_group = Rows / heads; // columns a block
    const int r = blockIdx.y / groups, grp = blockIdx.y % groups;
    const int first = column0 + r * width + grp * per_group;
    const int cols  = min(per_group, row_columns - grp * per_group);
    // All four warps can check the complete panel before any block barrier.
    if constexpr (RowTiles < 4 && Tiles == 2) {
        const int end = lane < cols ? positions[first + lane] + 1 : 0;
        if (!__any_sync(0xffffffffU,
                        end > top_k && end > static_cast<int>(blockIdx.x) * (Tiles * kMmaKeys)))
            return;
    }
    if (tid < per_group) {
        int n = 0;
        if (tid < cols) {
            n = positions[first + tid] + 1;
            if (n <= top_k) n = 0;
        }
        s_n[tid] = n;
    }
    __syncthreads();
    int reach = 0;
    for (int c = 0; c < per_group; ++c) reach = max(reach, s_n[c]);
    const int s_begin = blockIdx.x * kMmaKeys * Tiles;
    if (s_begin >= reach) return;
    const int b       = first / width;
    const int binding = gemma4_kv_binding(a, b);
    // The queries (rows c * H + h) and their weights; rows of absent columns are zero.
    for (int i = tid; i < Rows * (kDim / 8); i += blockDim.x) {
        const int row = i / (kDim / 8), part = i % (kDim / 8);
        const int c = row / heads;
        uint4 v     = make_uint4(0, 0, 0, 0);
        if (c < cols) {
            v = *reinterpret_cast<const uint4*>(q +
                                                static_cast<std::int64_t>(first) * heads * kDim +
                                                static_cast<std::int64_t>(row) * kDim + part * 8);
        }
        *reinterpret_cast<uint4*>(sa + row * kMmaStride + part * 8) = v;
    }
    if (tid < Rows) {
        const int c = tid / heads;
        sw[tid] =
            c < cols
                ? weight_scale *
                      __bfloat162float(head_weights[static_cast<std::int64_t>(first) * heads + tid])
                : 0.0F;
    }
    const int row0 = warp % RowTiles * 16;
    const int key0 = warp / RowTiles * Keys;
    // The widened storage holds 64 rows, exactly the size of one key page.
    // Once each warp has read its query fragments, use that storage as the
    // other side of a two-page key pipeline.
    static_assert(kMmaKeys == (1 << kGemma4PageTokensLog2));
    const auto issue = [&](int s0, __nv_bfloat16* dst) {
        const auto* start = row_at(keys, a, binding, s0, kDim);
        const int valid   = min(kMmaKeys, reach - s0);
        // With flat storage a wrapped row still needs its own slot.
        const bool ring = a.tables == nullptr && reach > a.capacity;
#pragma unroll
        for (int i = tid; i < kMmaKeys * (kDim / 8); i += 128) {
            const int row = i / (kDim / 8), part = i % (kDim / 8);
            const auto* ptr = row >= valid ? start
                              : ring       ? row_at(keys, a, binding, s0 + row, kDim)
                                           : start + row * kDim;
            cp_async_zfill<16, Cache::cg>(dst + row * kMmaStride + part * 8, ptr + part * 8,
                                          row < valid ? 16 : 0);
        }
        cp_commit();
    };
    unsigned af[kDim / 16][4];
    if constexpr (Pipeline) {
        issue(s_begin, sb);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kDim; k += 16) {
            auto* frag = af[k / 16];
            ldmatrix_x4(frag[0], frag[1], frag[2], frag[3],
                        smem_addr(sa + (row0 + (lane & 15)) * kMmaStride + k + (lane >> 4) * 8));
        }
    }
    for (int tile = 0; tile < Tiles; ++tile) {
        const int s0 = s_begin + tile * kMmaKeys;
        if (s0 >= reach) break;
        if constexpr (Pipeline) {
            cp_wait<0>();
            __syncthreads(); // current keys are ready and previous reads are complete
            if (tile + 1 < Tiles && reach - s0 > kMmaKeys) {
                issue(s0 + kMmaKeys, (tile & 1) ? sb : sa);
            }
        } else {
            __syncthreads(); // the previous tile's keys are read
            for (int i = tid; i < kMmaKeys * (kDim / 8); i += blockDim.x) {
                const int row = i / (kDim / 8), part = i % (kDim / 8);
                uint4 v = make_uint4(0, 0, 0, 0);
                if (s0 + row < reach) {
                    v = *reinterpret_cast<const uint4*>(row_at(keys, a, binding, s0 + row, kDim) +
                                                        part * 8);
                }
                *reinterpret_cast<uint4*>(sb + row * kMmaStride + part * 8) = v;
            }
            __syncthreads();
        }
        float acc[Keys / 8][4];
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
        if constexpr (Pipeline) {
            const auto* current = (tile & 1) ? sa : sb;
#pragma unroll
            for (int k = 0; k < kDim; k += 16) {
                const auto* qfrag = af[k / 16];
#pragma unroll
                for (int n = 0; n < Keys / 8; n += 2) {
                    unsigned bf[4];
                    const auto* ptr = current +
                                      (key0 + n * 8 + (lane & 7) + 8 * (lane >> 4)) * kMmaStride +
                                      k + (lane & 8);
                    ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], smem_addr(ptr));
#pragma unroll
                    for (int pair = 0; pair < 2; pair++) {
                        auto* z = acc[n + pair];
                        mma_bf16(z[0], z[1], z[2], z[3], qfrag[0], qfrag[1], qfrag[2], qfrag[3],
                                 bf[2 * pair], bf[2 * pair + 1]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < kDim; k += 16) {
                const auto ld = [&](const __nv_bfloat16* base, int row, int col) {
                    return *reinterpret_cast<const unsigned*>(base + row * kMmaStride + col);
                };
                const unsigned a0 = ld(sa, row0 + g, k + 2 * t4);
                const unsigned a1 = ld(sa, row0 + g + 8, k + 2 * t4);
                const unsigned a2 = ld(sa, row0 + g, k + 2 * t4 + 8);
                const unsigned a3 = ld(sa, row0 + g + 8, k + 2 * t4 + 8);
#pragma unroll
                for (int n = 0; n < Keys / 8; ++n) {
                    const unsigned b0 = ld(sb, key0 + n * 8 + g, k + 2 * t4);
                    const unsigned b1 = ld(sb, key0 + n * 8 + g, k + 2 * t4 + 8);
                    mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        // Rows row0 + g and row0 + g + 8: weight times ReLU, summed over each column's H rows
        // (lanes whose g differ in the low log2(H) bits).
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = row0 + g + half * 8;
            const float w = sw[row];
            const int c   = row / heads;
#pragma unroll
            for (int n = 0; n < Keys / 8; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = w * fmaxf(acc[n][half * 2 + j], 0.0F);
                    for (int o = 4; o < 4 * heads && o < 32; o <<= 1) {
                        v += __shfl_xor_sync(0xFFFFFFFFU, v, o);
                    }
                    const int s = s0 + key0 + n * 8 + 2 * t4 + j;
                    if (row % heads == 0 && c < cols && s < s_n[c]) {
                        scores[static_cast<std::int64_t>(first + c - column0) * stride + s] = v;
                    }
                }
            }
        }
    }
}

// One warp: the digit (at `shift`) of the *need-th largest key under `prefix`, from the 256 counts
// of that digit. *prefix takes the digit, *need the rank among the keys that share it.
__device__ __forceinline__ void take_digit(const int* hist, int shift, std::uint32_t prefix,
                                           std::uint32_t* s_prefix, int* s_need) {
    // Lane zero owns the largest eight bins. Count an entire
    // lane before selecting the unique lane containing the rank.
    const int lane = threadIdx.x & 31;
    int local[8];
    int count = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        local[j] = hist[255 - 8 * lane - j];
        count += local[j];
    }
    int through = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffU, through, offset);
        if (lane >= offset) through += prev;
    }
    const int rank = *s_need;
    __syncwarp();
    if (rank > through - count && rank <= through) {
        int need = rank - (through - count);
        int bin  = 255 - 8 * lane;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (need <= local[j]) break;
            need -= local[j];
            --bin;
        }
        *s_need   = need;
        *s_prefix = prefix | (static_cast<std::uint32_t>(bin) << shift);
    }
}

// One tile of the set in increasing position, a key a thread: every key above the threshold, and
// the first `ties` equal to it. *written and *ties_seen: the set's size and the equal keys before
// the tile, then after it.
__device__ __forceinline__ void emit_tile(int s, bool valid, std::uint32_t k,
                                          std::uint32_t threshold, int ties, std::int32_t* out,
                                          int* warp_sums, int* written, int* ties_seen) {
    const bool above = valid && k > threshold;
    const bool equal = valid && k == threshold;
    // Count both predicates at once. A tile has at most 1024 keys,
    // so neither field can carry or reach the sign bit. The first
    // remaining ties are the only equal keys admitted into this tile.
    static_assert(kSelectThreads < (1 << 15));
    const int flags  = (int(above) << 16) | int(equal);
    int total        = 0;
    const int before = block_exclusive_scan(flags, warp_sums, &total);
    const int left   = max(0, ties - *ties_seen);
    const int prior  = before & 0xffff;
    const int slot   = (before >> 16) + min(prior, left);
    if (above || (equal && prior < left)) out[*written + slot] = s;
    *written += (total >> 16) + min(total & 0xffff, left);
    *ties_seen += total & 0xffff;
}

// Keep the initial split interval resident. Each warp scans its
// consecutive buckets, each lane the buckets of one position in
// each stripe. Only one warp then needs to resolve the exact lane.
__device__ __forceinline__ void resident_rank(const unsigned (&keys)[16], int n, int top_k,
                                              unsigned& out, int& ties, int* warp_sums) {
    constexpr int first_bits = 12;
    static_assert(kSelectThreads == 1024);
    constexpr unsigned full = 0xffffffffu;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int first = 32 * warp * 16 + lane;
    __shared__ int bins[1 << first_bits], winning;
    const auto sum = [](int value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return __reduce_add_sync(0xffffffffu, value);
#else
#    pragma unroll
        for (int i = 16; i; i /= 2) value += __shfl_xor_sync(0xffffffffu, value, i);
        return value;
#endif
    };
    int need        = top_k;
    unsigned prefix = 0;
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift     = pass == 0 ? 20 : pass == 1 ? 10 : 0;
        const int count     = pass == 0 ? 4096 : 1024;
        const int runs      = count / kSelectThreads;
        const unsigned mask = pass == 0 ? 0u : pass == 1 ? 0xfff00000u : 0xfffffc00u;
#pragma unroll
        for (int j = 0; j < runs; ++j) bins[tid + j * kSelectThreads] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const auto key = keys[i];
            if (first + 32 * i < n && (key & mask) == prefix)
                atomicAdd(&bins[(key >> shift) & (count - 1)], 1);
        }
        __syncthreads();
        int bucket[4], total = 0;
#pragma unroll
        for (int j = 0; j < runs; ++j) {
            bucket[j] = bins[count - 1 - (warp * runs + j) * 32 - lane];
            total += bucket[j];
        }
        total = sum(total);
        if (!lane) warp_sums[warp] = total;
        __syncthreads();
        int prior = sum(lane < warp ? warp_sums[lane] : 0);
        if (need > prior && need <= prior + total) {
#pragma unroll
            for (int j = 0; j < runs; ++j) {
                const int stripe = sum(bucket[j]);
                if (need > prior && need <= prior + stripe) {
                    int run = bucket[j];
#pragma unroll
                    for (int i = 1; i < 32; i *= 2) {
                        int v = __shfl_up_sync(full, run, i);
                        if (lane >= i) run += v;
                    }
                    const int before = prior + run - bucket[j];
                    if (need > before && need <= before + bucket[j]) {
                        out =
                            prefix | (unsigned(count - 1 - (warp * runs + j) * 32 - lane) << shift);
                        ties    = need - before;
                        winning = bucket[j];
                    }
                }
                prior += stripe;
            }
        }
        __syncthreads();
        prefix = out;
        need   = ties;
        // A whole bucket fits. Its lower bound includes precisely
        // this bucket's members or greater keys in the final scan.
        if (need == winning) break;
    }
}

// Stream a long row in runs of up to 32 x 1024 keys. A warp owns a consecutive
// segment, with one key per lane in each of up to 32 stripes. Only its totals
// cross warp boundaries. Use absolute key order to break ties as in emit_tile.
__device__ __forceinline__ void emit_runs(int n, const float* row, unsigned threshold, int ties,
                                          std::int32_t* out, int* warp_sums, int& written,
                                          int& ties_seen) {
    constexpr int Stripes   = 32;
    constexpr unsigned full = 0xffffffffu;
    static_assert(kSelectThreads == 1024);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned below = (1u << lane) - 1;
    // Each run contains at most 32768 positions. Both counts therefore fit
    // in the two unsigned 16-bit fields even if every key ties.
    for (int base = 0; base < n;) {
        const int length  = min(n - base, Stripes * kSelectThreads);
        const int stripes = (length + kSelectThreads - 1) / kSelectThreads;
        const int start   = 32 * warp * stripes + lane;
        // A lane remembers the comparison bits of one key per stripe.
        unsigned gt = 0, eq = 0;
#pragma unroll 4
        for (int j = 0; j < stripes; ++j) {
            const int pos = start + 32 * j;
            if (pos < length) {
                const unsigned k = order_key(row[base + pos]);
                gt |= unsigned(k > threshold) << j;
                eq |= unsigned(k == threshold) << j;
            }
        }
        unsigned count = (unsigned(__popc(gt)) << 16) + __popc(eq);
#pragma unroll
        for (int d = 16; d; d >>= 1) count += __shfl_xor_sync(full, count, d);
        __syncthreads(); // all warps have read the preceding run
        if (lane == 0) warp_sums[warp] = int(count);
        __syncthreads();
        // Each warp scans the same 32 counts and takes its own exclusive prefix.
        unsigned through = unsigned(warp_sums[lane]);
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const unsigned v = __shfl_up_sync(full, through, d);
            if (lane >= d) through += v;
        }
        const unsigned total = __shfl_sync(full, through, 31);
        unsigned prior       = __shfl_sync(full, through, warp) - count;
        // Ballots now supply both prefixes inside a stripe, without a block scan.
        const int left = max(0, ties - ties_seen);
#pragma unroll 4
        for (int j = 0; j < stripes; ++j) {
            const unsigned above = __ballot_sync(full, gt & 1);
            const unsigned equal = __ballot_sync(full, eq & 1);
            const int before     = int(prior & 0xffffu) + __popc(equal & below);
            const int larger     = int(prior >> 16) + __popc(above & below);
            if ((gt & 1) || ((eq & 1) && before < left)) {
                out[written + larger + min(before, left)] = base + start + 32 * j;
            }
            prior += (unsigned(__popc(above)) << 16) + __popc(equal);
            gt >>= 1;
            eq >>= 1;
        }
        written += int(total >> 16) + min(int(total & 0xffffu), left);
        ties_seen += int(total & 0xffffu);
        base += length;
    }
}

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
// A 12-bit digit includes the sign, exponent and three leading mantissa bits.
// Two ten-bit digits then suffice even if a tie spans the whole column.
__global__ __launch_bounds__(kSelectThreads) void select_stream_kernel(
    const std::int32_t* positions, int column0, int top_k, const float* scores, int stride,
    std::int32_t* indices, std::int32_t* counts) {
    __shared__ int warp_sums[32];
    __shared__ std::uint32_t s_prefix;
    __shared__ int s_need;
    const int t       = column0 + blockIdx.x;
    const int tid     = threadIdx.x;
    const int n       = positions[t] + 1;
    std::int32_t* out = indices + static_cast<std::int64_t>(t) * top_k;
    if (n <= top_k) {
        for (int i = tid; i < top_k; i += kSelectThreads) out[i] = i < n ? i : -1;
        if (tid == 0) counts[t] = n;
        return;
    }
    const float* row_scores  = scores + static_cast<std::int64_t>(blockIdx.x) * stride;
    constexpr unsigned full  = 0xffffffffU;
    constexpr int first_bits = 12;
    constexpr int first_bins = 1 << first_bits;
    constexpr int stages     = 3;
    __shared__ int bins[first_bins];
    __shared__ int winners;
    const int warp = tid >> 5, lane = tid & 31;
    unsigned prefix = 0;
    int need        = top_k;
#    pragma unroll
    for (int pass = 0; pass < stages; ++pass) {
        const int shift     = pass == 0 ? 32 - first_bits : pass == 1 ? 10 : 0;
        const int width     = pass == 0 ? first_bits : pass == 1 ? 22 - first_bits : 10;
        const unsigned mask = pass == 0 ? 0U : ~0U << (width + shift);
        const int count     = 1 << width;
        const int items     = count / kSelectThreads;
#    pragma unroll
        for (int j = 0; j < items; j++) bins[j * kSelectThreads + tid] = 0;
        __syncthreads();
        const auto vote = [&](unsigned k) {
            if ((k & mask) == prefix) {
                const int digit = (k >> shift) & (count - 1);
                atomicAdd(bins + digit, 1);
            }
        };
#    pragma unroll 4
        for (int j = tid; j < n; j += kSelectThreads) vote(order_key(row_scores[j]));
        __syncthreads();
        // One contiguous run of buckets per warp. Descend across
        // warps, then through their stripes, then through lanes.
        int sum = 0;
        int local[first_bins / kSelectThreads];
#    pragma unroll
        for (int j = 0; j < items; ++j) {
            local[j] = bins[count - 1 - (warp * items + j) * 32 - lane];
            sum += local[j];
        }
        int total = __reduce_add_sync(full, sum);
        if (!lane) warp_sums[warp] = total;
        __syncthreads();
        int val    = warp_sums[lane];
        int before = __reduce_add_sync(full, lane < warp ? val : 0);
        if (need > before && need <= before + total) {
#    pragma unroll
            for (int j = 0; j < items; ++j) {
                int stripe = __reduce_add_sync(full, local[j]);
                if (need > before && need <= before + stripe) {
                    int run = local[j];
#    pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        int a = __shfl_up_sync(full, run, d);
                        if (lane >= d) run += a;
                    }
                    if (need > before + run - local[j] && need <= before + run) {
                        s_prefix = prefix |
                                   (unsigned(count - 1 - (warp * items + j) * 32 - lane) << shift);
                        s_need  = need - before - (run - local[j]);
                        winners = local[j];
                    }
                }
                before += stripe;
            }
        }
        __syncthreads();
        prefix = s_prefix;
        need   = s_need;
        // A whole bucket fits. The prefix's low bits are zero, so
        // every member is above it or ties at that lower bound.
        if (need == winners) break;
    }
    int written = 0, ties_seen = 0;
    const auto threshold = prefix;
    const int ties       = need;
    emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    if (!tid) counts[t] = written;
}
#endif

// One column a block: the exact top_k of its scores by an 8-bit radix select over the order keys
// (most significant byte first), then the set in increasing key position.
template <int Tiles>
__device__ __forceinline__ void select_row(const std::int32_t* positions, int column0, int top_k,
                                           const float* scores, int stride, std::int32_t* indices,
                                           std::int32_t* counts) {
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ std::uint32_t s_prefix;
    __shared__ int s_need;
    const int t       = column0 + blockIdx.x;
    const int tid     = threadIdx.x;
    const int n       = positions[t] + 1;
    std::int32_t* out = indices + static_cast<std::int64_t>(t) * top_k;
    if (n <= top_k) {
        for (int i = tid; i < top_k; i += kSelectThreads) out[i] = i < n ? i : -1;
        if (tid == 0) counts[t] = n;
        return;
    }
    const float* row_scores = scores + static_cast<std::int64_t>(blockIdx.x) * stride;
    // Load each valid score once. The same unsigned key feeds all
    // histogram passes and the final stable scan. Tiles==0 streams a
    // general row without a per-thread score cache.
    std::uint32_t resident[Tiles == 0 ? 1 : Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int i    = 32 * ((tid >> 5) * Tiles + tile) + (tid & 31);
        resident[tile] = i < n ? order_key(row_scores[i]) : 0U;
    }
    // The resident extension uses three wide digits instead of bytes.
    if constexpr (Tiles == 16) {
        resident_rank(resident, n, top_k, s_prefix, s_need, warp_sums);
    } else {
        // Radix select: the key of the top_k-th largest score, and how many keys equal to it to
        // take.
        if (tid == 0) {
            s_prefix = 0;
            s_need   = top_k;
        }
        std::uint32_t mask = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            const std::uint32_t prefix = s_prefix;
            if constexpr (Tiles == 0) {
                for (int s = tid; s < n; s += kSelectThreads) {
                    const std::uint32_t k = order_key(row_scores[s]);
                    if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255U], 1);
                }
            } else {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const std::uint32_t k = resident[tile];
                if (32 * ((tid >> 5) * Tiles + tile) + (tid & 31) < n && (k & mask) == prefix)
                    atomicAdd(&hist[(k >> shift) & 255U], 1);
            }
            }
        __syncthreads();
        if (tid < 32) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        mask |= 255U << shift;
        __syncthreads();
        }
    }
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
        // One consecutive run per warp. Each 16-bit field counts at
        // most 16384 keys including equal scores on the last stripe.
        constexpr unsigned full = 0xffffffffU;
        const int lane = tid & 31, warp = tid >> 5;
        const int first = 32 * warp * Tiles + lane;
        unsigned gt = 0, eq = 0;
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const bool valid = first + 32 * tile < n;
            gt |= unsigned(valid && resident[tile] > threshold) << tile;
            eq |= unsigned(valid && resident[tile] == threshold) << tile;
        }
        unsigned count = (unsigned(__popc(gt)) << 16) + __popc(eq);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        count = __reduce_add_sync(full, count);
#else
#    pragma unroll
        for (int j = 16; j; j >>= 1) count += __shfl_xor_sync(full, count, j);
#endif
        if (!lane) warp_sums[warp] = int(count);
        __syncthreads();
        unsigned total = unsigned(warp_sums[lane]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        unsigned prior = __reduce_add_sync(full, lane < warp ? total : 0U);
        total          = __reduce_add_sync(full, total);
#else
#    pragma unroll
        for (int j = 1; j < 32; j *= 2) {
            unsigned x = __shfl_up_sync(full, total, j);
            if (lane >= j) total += x;
        }
        unsigned prior = __shfl_sync(full, total, warp) - count;
        total          = __shfl_sync(full, total, 31);
#endif
        const unsigned below = (1U << lane) - 1;
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            unsigned a = __ballot_sync(full, gt & 1), e = __ballot_sync(full, eq & 1);
            int before = int(prior & 0xffffU) + __popc(e & below);
            int larger = int(prior >> 16) + __popc(a & below);
            if ((gt & 1) || ((eq & 1) && before < ties))
                out[larger + min(before, ties)] = first + 32 * tile;
            prior += (unsigned(__popc(a)) << 16) + __popc(e);
            gt >>= 1;
            eq >>= 1;
        }
        written = int(total >> 16) + min(int(total & 0xffffU), ties);
    }
    for (int i = written + tid; i < top_k; i += kSelectThreads) out[i] = -1;
    if (tid == 0) counts[t] = written;
}

template <bool Cache, bool Extended = false>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Extended) {
        select_row<16>(positions, column0, top_k, scores, stride, indices, counts);
    } else if constexpr (Cache) {
        const int n = positions[column0 + blockIdx.x] + 1;
        if (n <= 4 * kSelectThreads) {
            select_row<4>(positions, column0, top_k, scores, stride, indices, counts);
        } else {
            select_row<8>(positions, column0, top_k, scores, stride, indices, counts);
        }
    } else {
        select_row<0>(positions, column0, top_k, scores, stride, indices, counts);
    }
}

// The same set by many blocks a column: grid (chunks, columns), `chunk` scores a block
// (dsa_select_split), kDsaSplitPasses launches. Launch `pass` adds up the column's counts of the
// digit before (each chunk left its own), takes that digit, and counts the next one in its chunk.
// The last launch knows the threshold and how many keys the chunks before its own put into the set,
// and writes its part. The grid covers the most keys a column may have: a chunk past the column's
// end leaves at once.
struct SplitChunk {
    // Two launches' counts in turn: bin b at (b % 32) * 8 + b / 32, eight bins a lane.
    int hist[2][256];
    std::uint32_t prefix; // the threshold's digits so far
    int need;             // the rank among the keys that share them
    int before;           // the keys above them in the chunks before this one
    int unused;
};

static_assert(sizeof(SplitChunk) % 16 == 0);

__global__ __launch_bounds__(kSelectThreads) void select_split_kernel(
    const std::int32_t* positions, int column0, int top_k, const float* scores, int stride,
    SplitChunk* table, int chunk, int pass, std::int32_t* indices, std::int32_t* counts) {
    __shared__ int hist[256];
    __shared__ int ahead[256]; // the part of hist from the chunks before this one
    __shared__ int warp_sums[32];
    __shared__ std::uint32_t s_prefix;
    __shared__ int s_need, s_before;
    const int t = column0 + blockIdx.y, c = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n       = positions[t] + 1;
    const bool last   = pass == kDsaSplitPasses - 1;
    std::int32_t* out = indices + static_cast<std::int64_t>(t) * top_k;
    if (n <= top_k) {
        if (!last || c != 0) return;
        for (int i = tid; i < top_k; i += kSelectThreads) out[i] = i < n ? i : -1;
        if (tid == 0) counts[t] = n;
        return;
    }
    const int base = c * chunk, end = min(n, base + chunk);
    if (base >= n) return;
    const float* row_scores = scores + static_cast<std::int64_t>(blockIdx.y) * stride;
    SplitChunk* row         = table + static_cast<std::int64_t>(blockIdx.y) * gridDim.x;
    std::uint32_t prefix = 0, mask = 0;
    int need = top_k, before = 0, ties_before = 0;
    if (pass > 0) {
        const int shift  = 32 - 8 * pass;
        const int chunks = (n - 1) / chunk + 1;
        prefix           = row[c].prefix;
        if (tid < 256) hist[tid] = ahead[tid] = 0;
        if (tid == 0) {
            s_need   = row[c].need;
            s_before = row[c].before;
        }
        __syncthreads();
        int all[8] = {}, own[8] = {};
        for (int i = warp; i < chunks; i += kSelectThreads / 32) {
            const int* counted = row[i].hist[(pass - 1) & 1] + lane * 8;
            const int4 lo = load_vec<int4>(counted), hi = load_vec<int4>(counted + 4);
            const int v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                all[j] += v[j];
                if (i < c) own[j] += v[j];
            }
        }
        if (warp < chunks) {
#pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(&hist[j * 32 + lane], all[j]);
        }
        if (warp < c) {
#pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(&ahead[j * 32 + lane], own[j]);
        }
        __syncthreads();
        if (warp == 0) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        __syncthreads();
        prefix          = s_prefix;
        need            = s_need;
        mask            = ~0U << shift;
        const int digit = (prefix >> shift) & 255U;
        ties_before     = ahead[digit];
        if (tid < 256 && tid > digit) atomicAdd(&s_before, ahead[tid]);
        __syncthreads();
        before = s_before;
    }
    if (!last) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int s = base + tid; s < end; s += kSelectThreads) {
            const std::uint32_t k = order_key(row_scores[s]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255U], 1);
        }
        __syncthreads();
        if (tid < 256) row[c].hist[pass & 1][lane * 8 + warp] = hist[tid];
        if (tid == 0) {
            row[c].prefix = prefix;
            row[c].need   = need;
            row[c].before = before;
        }
        return;
    }
    int written = before + min(ties_before, need), ties_seen = ties_before;
    for (int first = base; first < end; first += kSelectThreads) {
        const int s = first + tid;
        emit_tile(s, s < end, s < end ? order_key(row_scores[s]) : 0U, prefix, need, out, warp_sums,
                  &written, &ties_seen);
    }
    if (c == 0 && tid == 0) counts[t] = top_k;
}

// ---- attention --------------------------------------------------------------------------------

// Synchronous BF16 gather on targets without async copy.
__device__ __forceinline__ uint4 load_bf16_row8(const void* plane, const Gemma4KvAddress& a,
                                                int binding, int p, int lane) {
    const auto row = gemma4_kv_plane_offset(a, binding) +
                     static_cast<std::int64_t>(gemma4_kv_slot(a, binding, p)) * kAttnDim;
    return load_vec<uint4>(static_cast<const __nv_bfloat16*>(plane) + row + lane * 8);
}

// A part of one column a block (grid (splits, T)), four warps, the column's query heads as one
// m16 tile (rows past `heads` zero): per tile of kAttnTile selected keys (keys and values staged
// as BF16), warp w scores keys 8w..8w+7 on tensor cores (m16n8k16 BF16, FP32 sums), a warp per
// four heads runs the online softmax in FP32, and warp w adds P x V (P rounded to BF16) for
// dimensions 64w..64w+63. One part: the output; more: each part's max, sum and unnormalised
// output into `partial` ([T, splits] records of heads x (2 + D) floats), merged by combine_kernel.
template <bool Fp8, bool FullRows, bool Packed = false>
__global__ __launch_bounds__(kAttnThreads) void sparse_attention_kernel(
    const __nv_bfloat16* q, int heads, int width, Gemma4KvAddress a, const void* k, const void* v,
    const float* k_scale, const float* v_scale, const std::int32_t* indices,
    const std::int32_t* counts, int top_k, float scale, __nv_bfloat16* out, float* partial) {
    static_assert(!Packed || Fp8);
    using Elem          = std::conditional_t<Packed, std::uint8_t, __nv_bfloat16>;
    constexpr int Pitch = Packed ? kAttnDim + 16 : kAttnStride;
    __shared__ __align__(16) Elem sk[kAttnTile * Pitch], sv[kAttnTile * Pitch];
    __shared__ __align__(16) __nv_bfloat16 sp[kAttnMaxHeads * kAttnPStride];
    __shared__ float ss[kAttnMaxHeads][kAttnTile + 1];
    __shared__ float sm[kAttnMaxHeads], sl[kAttnMaxHeads], salpha[kAttnMaxHeads];
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int splits = gridDim.x, part = blockIdx.x;
    const int b     = t / width;
    const int count = counts[t];
    // The part's keys: [begin, end) of the set, whole tiles.
    const int per           = (count + splits * kAttnTile - 1) / (splits * kAttnTile) * kAttnTile;
    const int begin         = min(count, part * per);
    const int n             = min(count, begin + per);
    const int binding       = gemma4_kv_binding(a, b);
    const std::int32_t* set = indices + static_cast<std::int64_t>(t) * top_k;
    // The queries' A fragments for the 16 steps of K = 256, held for every tile.
    const __nv_bfloat16* qt = q + static_cast<std::int64_t>(t) * heads * kAttnDim;
    const auto qword        = [&](int h, int d) {
        return h < heads ? *reinterpret_cast<const unsigned*>(qt + h * kAttnDim + d) : 0U;
    };
    unsigned qa[kAttnDim / 16][4];
#pragma unroll
    for (int s = 0; s < kAttnDim / 16; ++s) {
        const int d = s * 16 + 2 * t4;
        qa[s][0]    = qword(g, d);
        qa[s][1]    = qword(g + 8, d);
        qa[s][2]    = qword(g, d + 8);
        qa[s][3]    = qword(g + 8, d + 8);
    }
    // When the fourth warp group is used, all rows fit in four
    // independent register pairs per warp. Padded rows are discarded.
    constexpr int kRows = kAttnMaxHeads / (kAttnThreads / 32);
    float maxima[kRows], totals[kRows];
    if constexpr (FullRows) {
#pragma unroll
        for (int i = 0; i < kRows; i++) {
            maxima[i] = -INFINITY;
            totals[i] = 0.f;
        }
    } else {
        for (int i = tid; i < kAttnMaxHeads * kAttnPStride; i += kAttnThreads) {
            sp[i] = __float2bfloat16(0.0F); // the rows past `heads` stay zero
        }
        if (tid < kAttnMaxHeads) {
            sm[tid]     = -INFINITY;
            sl[tid]     = 0.0F;
            salpha[tid] = 1.0F;
        }
    }
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0F;
    // In BF16 or a packed row gather, let each warp load exactly the K rows it scores and the V
    // columns it multiplies. It can then reuse each plane after its own last read, with only the
    // two CTA exchanges for scores and probabilities left.
    static_assert(kAttnTile == 32 && kAttnDim == 256 && kAttnThreads == 128);
    constexpr bool Pipeline = (!Fp8 || Packed) && NINFERNO_HAS_CP_ASYNC;
    const auto slot_of      = [&](int from) {
        return lane < n - from ? gemma4_kv_slot(a, binding, set[from + lane]) : 0;
    };
    const auto gather = [&](bool values, int slot, int live) {
        const auto start = gemma4_kv_plane_offset(a, binding);
        if constexpr (Packed) {
            // Two rows per K instruction, eight rows of this warp's slice for V.
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int r          = values ? 8 * i + (lane >> 2) : 8 * warp + 2 * i + (lane >> 4);
                int d          = values ? 64 * warp + 16 * (lane & 3) : 16 * (lane & 15);
                int id         = __shfl_sync(0xffffffffU, slot, r);
                const auto idx = start + std::int64_t(id) * kAttnDim + d;
                cp_async_zfill<16>((values ? sv : sk) + r * Pitch + d,
                                   static_cast<const std::uint8_t*>(values ? v : k) + idx,
                                   r < live ? 16 : 0);
            }
        } else {
            // K takes a whole row at once. For V, four groups of eight lanes each
            // read this warp's 64 columns in one row.
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r       = values ? i * 4 + (lane >> 3) : warp * 8 + i;
                const int d       = values ? warp * 64 + (lane & 7) * 8 : lane * 8;
                const int address = __shfl_sync(0xffffffffu, slot, r);
                const auto idx    = start + static_cast<std::int64_t>(address) * kAttnDim + d;
                cp_async_zfill<16>((values ? sv : sk) + r * kAttnStride + d,
                                   static_cast<const __nv_bfloat16*>(values ? v : k) + idx,
                                   r < live ? 16 : 0);
            }
        }
        cp_commit();
    };
    int next_slot = 0;
    if constexpr (Pipeline) {
        if (begin < n) {
            next_slot = slot_of(begin);
            gather(false, next_slot, n - begin);
        }
    }
    for (int base = begin; base < n; base += kAttnTile) {
        const int tile = min(kAttnTile, n - base);
        float k_self = 0.f, v_self = 0.f;
        if constexpr (Packed) {
            // Lane i owns both scales for key i, also for the transposed value reads.
            const auto idx = gemma4_kv_plane_offset(a, binding) / kAttnDim + next_slot;
            if (lane < tile) {
                k_self = k_scale[idx];
                v_self = v_scale[idx];
            }
        }
        if constexpr (Pipeline) {
            __syncwarp(); // the previous V has been read
            gather(true, next_slot, tile);
            next_slot = slot_of(base + kAttnTile);
            cp_wait<1>(); // K is ready while V travels
            __syncwarp();
        } else {
            __syncthreads(); // the previous tile's keys, values and P are read
            if constexpr (!Fp8) {
                // The tile's keys and values: a warp a row at a time (32 lanes x 8 values).
                for (int r = warp; r < kAttnTile; r += kAttnThreads / 32) {
                    uint4 kp = make_uint4(0, 0, 0, 0), vp = make_uint4(0, 0, 0, 0);
                    if (r < tile) {
                        const int p = set[base + r];
                        kp          = load_bf16_row8(k, a, binding, p, lane);
                        vp          = load_bf16_row8(v, a, binding, p, lane);
                    }
                    *reinterpret_cast<uint4*>(sk + r * kAttnStride + lane * 8) = kp;
                    *reinterpret_cast<uint4*>(sv + r * kAttnStride + lane * 8) = vp;
                }
            } else {
                // Resolve all 32 slot addresses together, one key per lane.
                const int pos    = lane < tile ? set[base + lane] : 0;
                const int own    = lane < tile ? gemma4_kv_slot(a, binding, pos) : 0;
                const auto start = gemma4_kv_plane_offset(a, binding);
#pragma unroll
                for (int r = warp; r < kAttnTile; r += kAttnThreads / 32) {
                    uint4 kp = make_uint4(0, 0, 0, 0), vp = make_uint4(0, 0, 0, 0);
                    const int slot = __shfl_sync(0xffffffffu, own, r);
                    const auto idx = start + static_cast<std::int64_t>(slot) * kAttnDim + lane * 8;
                    if (r < tile) {
                        const auto widen = [&](const void* plane, const float* scales) {
                            const auto codes = static_cast<const std::uint8_t*>(plane);
                            const uint2 w    = load_vec<uint2>(codes + idx);
                            const float sc   = scales[start / kAttnDim + slot];
                            const uint2 lo   = gemma4_fp8x4_to_bf16(w.x, sc),
                                        hi   = gemma4_fp8x4_to_bf16(w.y, sc);
                            return make_uint4(lo.x, lo.y, hi.x, hi.y);
                        };
                        kp = widen(k, k_scale);
                        vp = widen(v, v_scale);
                    }
                    store_vec(sk + r * kAttnStride + lane * 8, kp);
                    store_vec(sv + r * kAttnStride + lane * 8, vp);
                }
            }
            __syncthreads();
        }
        // Logits of keys 8w..8w+7 for the 16 heads.
        {
            float c0 = 0.0F, c1 = 0.0F, c2 = 0.0F, c3 = 0.0F;
            if constexpr (Packed) {
                const auto* kr = sk + (warp * 8 + g) * Pitch + 2 * t4;
                const float sc = __shfl_sync(0xffffffffU, k_self, warp * 8 + g);
#pragma unroll
                for (int s = 0; s < kAttnDim / 16; s++) {
                    const unsigned key =
                        unsigned(load_vec<unsigned short>(kr + s * 16)) |
                        (unsigned(load_vec<unsigned short>(kr + s * 16 + 8)) << 16);
                    const uint2 b0 = gemma4_fp8x4_to_bf16(key, sc);
                    mma_bf16(c0, c1, c2, c3, qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0.x, b0.y);
                }
            } else {
                const __nv_bfloat16* kr = sk + (warp * 8 + g) * kAttnStride + 2 * t4;
#pragma unroll
                for (int s = 0; s < kAttnDim / 16; ++s) {
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(kr + s * 16);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(kr + s * 16 + 8);
                    mma_bf16(c0, c1, c2, c3, qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
                }
            }
            const int key      = warp * 8 + 2 * t4;
            ss[g][key]         = c0;
            ss[g][key + 1]     = c1;
            ss[g + 8][key]     = c2;
            ss[g + 8][key + 1] = c3;
        }
        if constexpr (Pipeline) {
            __syncwarp(); // the current K has been read
            if (n - base > kAttnTile) { gather(false, next_slot, n - base - kAttnTile); }
        }
        __syncthreads();
        if constexpr (FullRows) {
            // A warp owns four heads, with one recurrent pair per head.
#pragma unroll
            for (int i = 0; i < kRows; i++) {
                const int h                 = warp + i * (kAttnThreads / 32);
                const float x               = lane < tile ? ss[h][lane] * scale : -INFINITY;
                const float m_new           = fmaxf(maxima[i], warp_max(x));
                const float p               = lane < tile ? __expf(x - m_new) : 0.0F;
                const float alpha           = __expf(maxima[i] - m_new);
                totals[i]                   = totals[i] * alpha + warp_sum(p);
                maxima[i]                   = m_new;
                sp[h * kAttnPStride + lane] = __float2bfloat16(p);
                if (lane == 0) salpha[h] = alpha;
            }
        } else {
            // Online softmax a head at a time (a warp a head, a lane a key).
            for (int h = warp; h < heads; h += kAttnThreads / 32) {
                const float x = lane < tile ? ss[h][lane] * scale : -INFINITY;
                float mx      = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, o));
            const float m_new           = fmaxf(sm[h], mx);
            const float p               = lane < tile ? __expf(x - m_new) : 0.0F;
            const float sum             = warp_sum(p);
            sp[h * kAttnPStride + lane] = __float2bfloat16(p);
            if (lane == 0) {
                const float alpha = __expf(sm[h] - m_new);
                salpha[h]         = alpha;
                sl[h]             = sl[h] * alpha + sum;
                sm[h]             = m_new;
            }
            }
        }
        if constexpr (Pipeline) {
            // Finish V. The following K, when present, stays in flight through PV.
            if (n - base > kAttnTile) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();
        // P x V for dimensions 64w..64w+63 (eight n-tiles, two steps of K = 32 keys).
        const float alpha0 = salpha[g], alpha1 = salpha[g + 8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i][0] *= alpha0;
            acc[i][1] *= alpha0;
            acc[i][2] *= alpha1;
            acc[i][3] *= alpha1;
        }
#pragma unroll
        for (int s = 0; s < kAttnTile / 16; ++s) {
            const __nv_bfloat16* pr = sp + g * kAttnPStride + s * 16 + 2 * t4;
            const unsigned a0       = *reinterpret_cast<const unsigned*>(pr);
            const unsigned a1       = *reinterpret_cast<const unsigned*>(pr + 8 * kAttnPStride);
            const unsigned a2       = *reinterpret_cast<const unsigned*>(pr + 8);
            const unsigned a3       = *reinterpret_cast<const unsigned*>(pr + 8 * kAttnPStride + 8);
            if constexpr (Packed) {
                // The transpose groups two adjacent features per element. MMA tiles
                // alternate even and odd columns, restored at the paired stores.
                const unsigned row     = smem_addr(sv + (s * 16 + (lane & 15)) * Pitch + warp * 64);
                const int pos          = s * 16 + 2 * t4;
                const auto low_scales  = make_float2(__shfl_sync(0xffffffffU, v_self, pos),
                                                     __shfl_sync(0xffffffffU, v_self, pos + 1));
                const auto high_scales = make_float2(__shfl_sync(0xffffffffU, v_self, pos + 8),
                                                     __shfl_sync(0xffffffffU, v_self, pos + 9));
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    unsigned lo, hi;
                    ldmatrix_x2_t(lo, hi, row + i * 8);
                    const auto even = gemma4_fp8x4_to_bf16_keys(__byte_perm(lo, hi, 0x6420),
                                                                low_scales, high_scales);
                    const auto odd  = gemma4_fp8x4_to_bf16_keys(__byte_perm(lo, hi, 0x7531),
                                                                low_scales, high_scales);
                    mma_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, even.x,
                             even.y);
                    mma_bf16(acc[i + 1][0], acc[i + 1][1], acc[i + 1][2], acc[i + 1][3], a0, a1, a2,
                             a3, odd.x, odd.y);
                }
            } else {
                const unsigned row = static_cast<unsigned>(__cvta_generic_to_shared(
                    sv + (s * 16 + (lane & 15)) * kAttnStride + warp * 64));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned b0 = 0, b1 = 0;
                    ldmatrix_x2_t(b0, b1, row + i * 8 * sizeof(__nv_bfloat16));
                    mma_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }
    if constexpr (FullRows) {
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < kRows; i++) {
                const int h = warp + i * (kAttnThreads / 32);
                sm[h]       = maxima[i];
                sl[h]       = totals[i];
            }
        }
    }
    __syncthreads(); // sm and sl final (also for a part with no keys)
    float* rec = splits == 1 ? nullptr
                             : partial + (static_cast<std::int64_t>(t) * splits + part) * heads *
                                             (2 + kAttnDim);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int h = g + half * 8;
        if (h >= heads) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Pair adjacent even/odd features back into the original order.
            const int col  = Packed ? (i / 2) * 16 + 4 * t4 + 2 * (i & 1) : i * 8 + 2 * t4;
            const int d    = warp * 64 + col;
            const int pick = half * 2 + (Packed ? (i & 1) : 0);
            const float x  = acc[Packed ? (i & ~1) : i][pick],
                        y  = acc[Packed ? (i | 1) : i][pick + !Packed];
            if (splits == 1) {
                const auto pair =
                    __floats2bfloat162_rn(n > 0 ? x / sl[h] : 0.f, n > 0 ? y / sl[h] : 0.f);
                auto* dst = out + (static_cast<std::int64_t>(t) * heads + h) * kAttnDim + d;
                if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0) {
                    store_vec(dst, pair);
                } else {
                    dst[0] = pair.x;
                    dst[1] = pair.y;
                }
            } else {
                store_vec(rec + h * (2 + kAttnDim) + 2 + d, make_float2(x, y));
            }
        }
    }
    if (splits > 1 && tid < heads) {
        rec[tid * (2 + kAttnDim)]     = sm[tid]; // -inf for an empty part
        rec[tid * (2 + kAttnDim) + 1] = sl[tid];
    }
}

// Multi-head calls give each head its own block along Y. A single
// head keeps the original loop and its one-dimensional grid.
template <bool Parallel>
__global__ __launch_bounds__(kAttnDim) void combine_kernel(const float* partial, int splits,
                                                           int heads, __nv_bfloat16* out) {
    const int t = blockIdx.x, d = threadIdx.x;
    const float* rec = partial + static_cast<std::int64_t>(t) * splits * heads * (2 + kAttnDim);
    const int begin  = Parallel ? static_cast<int>(blockIdx.y) : 0;
    const int end    = Parallel ? begin + 1 : heads;
    for (int h = begin; h < end; ++h) {
        float m = -INFINITY;
        for (int p = 0; p < splits; ++p) m = fmaxf(m, rec[(p * heads + h) * (2 + kAttnDim)]);
        float l = 0.0F, y = 0.0F;
        if (m != -INFINITY) {
            for (int p = 0; p < splits; ++p) {
                const float* r = rec + (p * heads + h) * (2 + kAttnDim);
                if (r[0] == -INFINITY) continue;
                const float w = __expf(r[0] - m);
                l += r[1] * w;
                y += r[2 + d] * w;
            }
        }
        out[(static_cast<std::int64_t>(t) * heads + h) * kAttnDim + d] =
            __float2bfloat16(l > 0.0F ? y / l : 0.0F);
    }
}

// Multiple heads at intermediate query widths. Each pair of output
// features can issue all of its loads before the coefficient chain.
// The producer writes a full pair even for an empty split. Suppress
// its arithmetic here, retaining the merge order of combine_kernel.
template <int Max>
__global__ __launch_bounds__(128) void combine_local_kernel(const float* partial, int splits,
                                                            int heads, __nv_bfloat16* out) {
    constexpr int pairs = (kAttnDim + 2) / 2;
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const auto* row =
        reinterpret_cast<const float2*>(partial) + (std::int64_t(t) * splits * heads + h) * pairs;
    float2 stats[Max], vals[Max];
    float m = -INFINITY;
#pragma unroll
    for (int r = 0; r < Max; ++r) {
        if (r < splits) {
            stats[r] = row[r * heads * pairs];
            vals[r]  = row[r * heads * pairs + 1 + d];
            m        = fmaxf(m, stats[r].x);
        }
    }
    float l = 0.f, x = 0.f, y = 0.f;
#pragma unroll
    for (int r = 0; r < Max; ++r) {
        if (r < splits && stats[r].x != -INFINITY) {
            const float w = __expf(stats[r].x - m);
            l += stats[r].y * w;
            x += vals[r].x * w;
            y += vals[r].y * w;
        }
    }
    auto* dst = out + (std::int64_t(t) * heads + h) * kAttnDim + 2 * d;
    dst[0]    = __float2bfloat16(l > 0 ? x / l : 0.f);
    dst[1]    = __float2bfloat16(l > 0 ? y / l : 0.f);
}

// Sixteen partials fit in half a warp. The producer stores a float pair per
// lane even in an empty split, and both the record and its pitch are pair-aligned.
__global__ __launch_bounds__(128) void combine_sixteen_kernel(const float* partial, int heads,
                                                              __nv_bfloat16* out) {
    constexpr int kSplits = 16;
    constexpr int kPairs  = (2 + kAttnDim) / 2;
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, lane = d & 31;
    const auto* row = reinterpret_cast<const float2*>(partial) +
                      (static_cast<std::int64_t>(t) * kSplits * heads + h) * kPairs;
    const auto stat = row[(lane & 15) * heads * kPairs];
    float2 values[kSplits];
#pragma unroll
    for (int p = 0; p < kSplits; ++p) values[p] = row[p * heads * kPairs + d + 1];
    const float m        = warp_max<kSplits>(fmaxf(stat.x, -INFINITY));
    const bool live      = stat.x != -INFINITY;
    const float w        = live ? __expf(stat.x - m) : 0.0F;
    const unsigned valid = __ballot_sync(0xffffffffU, live);
    float l = 0.0F, x = 0.0F, y = 0.0F;
#pragma unroll
    for (int p = 0; p < kSplits; ++p) {
        const float wp = __shfl_sync(0xffffffffU, w, p);
        const float lp = __shfl_sync(0xffffffffU, stat.y, p);
        if ((valid >> p) & 1U) {
            l += lp * wp;
            x += values[p].x * wp;
            y += values[p].y * wp;
        }
    }
    auto* dst = out + (static_cast<std::int64_t>(t) * heads + h) * kAttnDim + 2 * d;
    dst[0]    = __float2bfloat16(l > 0.0F ? x / l : 0.0F);
    dst[1]    = __float2bfloat16(l > 0.0F ? y / l : 0.0F);
}

std::int32_t columns_per_tile(std::int32_t max_keys, std::int32_t tokens) {
    const std::size_t per = static_cast<std::size_t>(std::max(max_keys, 1)) * sizeof(float);
    return static_cast<std::int32_t>(
        std::clamp<std::size_t>(kBudget / per, 1, static_cast<std::size_t>(std::max(tokens, 1))));
}

int device_sms() {
    int device = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return sms;
}

// The chunks of any split selection: dsa_select_split gives an SM kDsaSplitMaxWaves at most.
std::size_t split_bytes() {
    return static_cast<std::size_t>(device_sms()) * kDsaSplitMaxWaves * sizeof(SplitChunk);
}

constexpr int kMaxSplits = 16;

// The parts a column's attention takes: enough blocks for two waves of the device's SMs.
int attention_splits(std::int32_t tokens) {
    const int t = std::max(tokens, 1);
    return std::clamp((2 * device_sms() + t - 1) / t, 1, kMaxSplits);
}

void require_bf16(const Tensor& x, const char* op, const char* name) {
    if (x.dtype != DType::BF16 || !x.is_contiguous()) {
        fail(op, std::string(name) + " must be contiguous BF16");
    }
}

} // namespace
} // namespace detail::dsa

bool try_dsa_prepare_index(const Tensor& k_raw, const Tensor& norm_weight, const Tensor& norm_bias,
                           float eps, const Tensor& positions, int batch,
                           const DsaIndexCache& cache, const DsaQueryNorm& query,
                           cudaStream_t stream) {
    using namespace detail::dsa;
    const int h = query.input.ne[0], t = k_raw.ne[1];
    if (h < 2048 || h > 8192 || h % 128 != 0 || t < 1 || t > 64 || batch < 1 || t % batch != 0 ||
        !(eps > 0) || !std::isfinite(eps))
        return false;
    const auto valid = [](const Tensor& x, int width, int rows = 1) {
        return x.data && x.dtype == DType::BF16 && x.ne[0] == width && x.ne[1] == rows &&
               x.ne[2] == 1 && x.ne[3] == 1 && x.is_contiguous();
    };
    if (!valid(k_raw, kDim, t) || !valid(norm_weight, kDim) || !valid(norm_bias, kDim) ||
        !valid(query.input, h, t) || !valid(query.weight, h) || !valid(query.bias, h) ||
        !valid(query.output, h, t) || positions.dtype != DType::I32 || !positions.data ||
        !positions.is_contiguous() || positions.numel() != t || !cache.keys.data ||
        overlaps(query.output, cache.keys))
        return false;
    for (const Tensor* x :
         {&k_raw, &norm_weight, &norm_bias, &positions, &cache.rows, &cache.stored,
          &cache.block_tables, &query.input, &query.weight, &query.bias}) {
        if (x->data && (overlaps(query.output, *x) || overlaps(cache.keys, *x))) return false;
    }
    const auto binding =
        detail::gemma4_kv_binding(as_layer(cache), kDim, 1, "try_dsa_prepare_index");
    if (binding.fp8) return false;
    const QueryNorm q{static_cast<const __nv_bfloat16*>(query.input.data),
                      static_cast<const __nv_bfloat16*>(query.weight.data),
                      static_cast<const __nv_bfloat16*>(query.bias.data),
                      static_cast<__nv_bfloat16*>(query.output.data), h};
    // The unrolled tree keeps the input and the gain in registers.
    // Avoid the second wave of query CTAs at that register count.
    const auto kernel = t > device_sms() ? index_keys_kernel<true>
                        : h <= 4096      ? index_keys_kernel<true, 16>
                                         : index_keys_kernel<true, 32>;
    kernel<<<dim3(t, 2), 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(k_raw.data),
                                           static_cast<const __nv_bfloat16*>(norm_weight.data),
                                           static_cast<const __nv_bfloat16*>(norm_bias.data), eps,
                                           static_cast<const std::int32_t*>(positions.data),
                                           t / batch, binding.address,
                                           static_cast<__nv_bfloat16*>(cache.keys.data), q);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void dsa_index_keys(const Tensor& k_raw, const Tensor& norm_weight, const Tensor& norm_bias,
                    float eps, const Tensor& positions, std::int32_t batch,
                    const DsaIndexCache& cache, cudaStream_t stream) {
    using namespace detail::dsa;
    constexpr const char* op = "dsa_index_keys";
    require_bf16(k_raw, op, "k_raw");
    require_bf16(norm_weight, op, "norm_weight");
    require_bf16(norm_bias, op, "norm_bias");
    const auto t = static_cast<std::int32_t>(k_raw.ne[1]);
    if (k_raw.ne[0] != kDim || norm_weight.numel() != kDim || norm_bias.numel() != kDim) {
        fail(op, "keys, weight and bias must be 128 wide");
    }
    if (batch < 1 || t % batch != 0 || positions.dtype != DType::I32 || positions.numel() != t) {
        fail(op, "positions must be I32 [T] with T a multiple of the batch");
    }
    if (t == 0) return;
    const detail::Gemma4KvBinding binding = detail::gemma4_kv_binding(as_layer(cache), kDim, 1, op);
    if (binding.fp8) fail(op, "the index cache is BF16");
    // Keep four warps per key until there are at least 512 independent blocks.
    if (t >= 2048) {
        // The extra broadcasts pay off with at least 32 active
        // warps per SM. One warp stores one key.
        const auto kernel =
            t / 32 >= device_sms() ? index_keys_warp_kernel<true> : index_keys_warp_kernel<false>;
        kernel<<<(t - 1) / 4 + 1, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_raw.data),
            static_cast<const __nv_bfloat16*>(norm_weight.data),
            static_cast<const __nv_bfloat16*>(norm_bias.data), eps,
            static_cast<const std::int32_t*>(positions.data), t / batch, binding.address,
            static_cast<__nv_bfloat16*>(cache.keys.data), t);
    } else {
        index_keys_kernel<<<t, kDim, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_raw.data),
            static_cast<const __nv_bfloat16*>(norm_weight.data),
            static_cast<const __nv_bfloat16*>(norm_bias.data), eps,
            static_cast<const std::int32_t*>(positions.data), t / batch, binding.address,
            static_cast<__nv_bfloat16*>(cache.keys.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t dsa_select_workspace_bytes(std::int32_t max_keys, std::int32_t tokens) {
    using namespace detail::dsa;
    return static_cast<std::size_t>(columns_per_tile(max_keys, tokens)) *
               static_cast<std::size_t>(std::max(max_keys, 1)) * sizeof(float) +
           split_bytes() + 512;
}

void dsa_select(const Tensor& q, const Tensor& head_weights, float weight_scale,
                const Tensor& positions, std::int32_t batch, const DsaIndexCache& cache,
                std::int32_t top_k, std::int32_t max_keys, WorkspaceArena& workspace,
                Tensor& indices, Tensor& counts, cudaStream_t stream) {
    using namespace detail::dsa;
    constexpr const char* op = "dsa_select";
    require_bf16(q, op, "q");
    require_bf16(head_weights, op, "head_weights");
    const auto heads = static_cast<std::int32_t>(head_weights.ne[0]);
    const auto t     = static_cast<std::int32_t>(head_weights.ne[1]);
    if (heads < 1 || heads > kDsaMaxIndexHeads ||
        q.numel() != static_cast<std::int64_t>(kDim) * heads * t) {
        fail(op, "q must be [128, H, T] beside head_weights [H, T], H <= 8");
    }
    if (batch < 1 || t % batch != 0 || positions.dtype != DType::I32 || positions.numel() != t) {
        fail(op, "positions must be I32 [T] with T a multiple of the batch");
    }
    if (top_k < 1 || indices.dtype != DType::I32 || indices.numel() != std::int64_t{top_k} * t ||
        counts.dtype != DType::I32 || counts.numel() != t) {
        fail(op, "indices must be I32 [top_k, T] and counts I32 [T]");
    }
    if (max_keys < 1) fail(op, "max_keys must be positive");
    if (t == 0) return;
    const detail::Gemma4KvBinding binding = detail::gemma4_kv_binding(as_layer(cache), kDim, 1, op);
    if (binding.fp8) fail(op, "the index cache is BF16");
    const std::int32_t tile  = columns_per_tile(max_keys, t);
    const std::int32_t width = t / batch;
    auto scope               = workspace.scope();
    Tensor scores            = workspace.alloc(DType::FP32, {max_keys, tile});
    // Tiles of whole rows (rows of at most `tile` columns), or parts of one row.
    const std::int32_t rows_per_tile = width <= tile ? tile / width : 1;
    const std::int32_t row_part      = width <= tile ? width : tile;
    const bool mma                   = kMmaRows % heads == 0 && heads <= 8;
    // Two or more input tiles must have live scores to amortize
    // staging. max_keys bounds every row in the call. A shorter
    // prefix can use the four-word version even with a larger pitch.
    auto select =
        (top_k >= 2 * kSelectThreads && max_keys > top_k && max_keys <= 8 * kSelectThreads)
            ? select_kernel<true>
            : select_kernel<false>;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if (top_k >= 2 * kSelectThreads && max_keys > 8 * kSelectThreads &&
        max_keys <= 16 * kSelectThreads && max_keys > top_k)
        select = select_stream_kernel;
#endif
    auto* const table = static_cast<SplitChunk*>(workspace.alloc_bytes(split_bytes()).data);
    const int sms     = device_sms();
    // The sets of `columns` columns, whose scores are in the tile.
    const auto choose = [&](std::int32_t column0, std::int32_t columns) {
        const auto* pos   = static_cast<const std::int32_t*>(positions.data);
        const auto* tiled = static_cast<const float*>(scores.data);
        auto* set         = static_cast<std::int32_t*>(indices.data);
        auto* size        = static_cast<std::int32_t*>(counts.data);
        const auto split =
            dsa_select_split(max_keys, columns, sms, device_class().compute_capability());
        if (split.chunks == 1) {
            const auto one = split.resident ? select_kernel<true, true> : select;
            one<<<columns, kSelectThreads, 0, stream>>>(pos, column0, top_k, tiled, max_keys, set,
                                                        size);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        for (int pass = 0; pass < kDsaSplitPasses; ++pass) {
            select_split_kernel<<<dim3(split.chunks, columns), kSelectThreads, 0, stream>>>(
                pos, column0, top_k, tiled, max_keys, table, split.keys, pass, set, size);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto launch = [&](std::int32_t column0, std::int32_t rows, std::int32_t row_columns) {
        if (mma) {
            const int per    = kMmaRows / heads;
            const int groups = (row_columns + per - 1) / per;
            dim3 grid((max_keys - 1) / (kMmaKeys * kMmaKeyTiles) + 1, rows * groups);
            // Only H4 and H8 amortize a fixed reduction across the measured range.
            auto score = heads == 4   ? score_mma_kernel<4, 4>
                         : heads == 8 ? score_mma_kernel<8, 4>
                                      : score_mma_kernel<0, 4>;
            // Spend spare CTAs on shorter key walks. Count the
            // unexpanded grid, including every query group.
            const bool spread =
                (heads == 4 || heads == 8) && max_keys > top_k && grid.x <= sms / grid.y;
            if (spread && row_columns > (heads == 4 ? 8 : 2)) {
                grid.x = (max_keys - 1) / (2 * kMmaKeys) + 1;
                score  = heads == 4 ? score_mma_kernel<4, 4, 2> : score_mma_kernel<8, 4, 2>;
            }
            // A single 16-row query panel fits. Partition the keys among warps.
            if (max_keys > top_k && row_columns <= 16 / heads) {
                score = heads == 1   ? score_mma_kernel<1, 1>
                        : heads == 2 ? score_mma_kernel<2, 1>
                        : heads == 4 ? score_mma_kernel<4, 1>
                                     : score_mma_kernel<8, 1>;
                // Trade query reuse across tiles with parallel CTAs only on small grids.
                if (spread || grid.x <= 16 / grid.y) {
                    grid.x = (max_keys - 1) / (2 * kMmaKeys) + 1;
                    score  = heads == 1   ? score_mma_kernel<1, 1, 2>
                             : heads == 2 ? score_mma_kernel<2, 1, 2>
                             : heads == 4 ? score_mma_kernel<4, 1, 2>
                                          : score_mma_kernel<8, 1, 2>;
                }
            } else if (heads == 4 && max_keys > top_k && row_columns <= 32 / heads) {
                // Two warps a half of the rows, each with half of the keys.
                score = score_mma_kernel<4, 2>;
                if (spread || grid.x <= 16 / grid.y) {
                    grid.x = (max_keys - 1) / (2 * kMmaKeys) + 1;
                    score  = score_mma_kernel<4, 2, 2>;
                }
            }
// The build's architecture, not NINFERNO_HAS_CP_ASYNC: that is 1 in the host's pass of every build.
#if !defined(NINFERNO_BUILD_ARCH) || NINFERNO_BUILD_ARCH >= 80
            // Two key pages use 34 KiB. Keep at most two such CTAs
            // per SM. An expanded two-page grid retains its old kernel.
            const auto full   = (max_keys - 1) / (kMmaKeys * kMmaKeyTiles) + 1;
            const auto blocks = static_cast<std::int64_t>(full) * grid.y;
            if (max_keys > top_k && grid.x == full && blocks > sms && blocks <= 2LL * sms) {
                if (heads == 4 && row_columns <= 4)
                    score = score_mma_kernel<4, 1, 8, true>;
                else if (heads == 4 && row_columns <= 8)
                    score = score_mma_kernel<4, 2, 8, true>;
                else if (heads == 8 && row_columns <= 2)
                    score = score_mma_kernel<8, 1, 8, true>;
            }
#endif
            score<<<grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(head_weights.data), weight_scale, heads,
                static_cast<const std::int32_t*>(positions.data), width, column0, row_columns,
                groups, binding.address, static_cast<const __nv_bfloat16*>(cache.keys.data), top_k,
                static_cast<float*>(scores.data), max_keys);
            CUDA_CHECK(cudaGetLastError());
            choose(column0, rows * row_columns);
            return;
        }
        const int groups = (row_columns + kScoreColumns - 1) / kScoreColumns;
        const dim3 grid((max_keys + kScoreKeys - 1) / kScoreKeys, rows * groups);
        score_kernel<<<grid, kScoreKeys * kScoreColumns, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(head_weights.data), weight_scale, heads,
            static_cast<const std::int32_t*>(positions.data), width, column0, row_columns, groups,
            binding.address, static_cast<const __nv_bfloat16*>(cache.keys.data), top_k,
            static_cast<float*>(scores.data), max_keys);
        CUDA_CHECK(cudaGetLastError());
        choose(column0, rows * row_columns);
    };
    if (width <= tile) {
        for (std::int32_t r0 = 0; r0 < batch; r0 += rows_per_tile) {
            launch(r0 * width, std::min(rows_per_tile, batch - r0), width);
        }
    } else {
        for (std::int32_t b = 0; b < batch; ++b) {
            for (std::int32_t j0 = 0; j0 < width; j0 += row_part) {
                launch(b * width + j0, 1, std::min(row_part, width - j0));
            }
        }
    }
}

std::size_t dsa_sparse_attention_workspace_bytes(std::int32_t tokens, std::int32_t heads) {
    using namespace detail::dsa;
    const int splits = attention_splits(tokens);
    if (splits == 1) return 0;
    return static_cast<std::size_t>(tokens) * splits * heads * (2 + kAttnDim) * sizeof(float) + 256;
}

void dsa_sparse_attention(const Tensor& q, const Gemma4KvLayer& kv, std::int32_t batch,
                          const Tensor& indices, const Tensor& counts, float scale,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    using namespace detail::dsa;
    constexpr const char* op = "dsa_sparse_attention";
    require_bf16(q, op, "q");
    require_bf16(out, op, "out");
    if (q.ne[0] != kAttnDim || q.ne[1] < 1 || q.ne[1] > kAttnMaxHeads) {
        fail(op, "q must be BF16 [256, Hq, T], Hq <= 16");
    }
    const auto heads = static_cast<std::int32_t>(q.ne[1]);
    const auto t     = static_cast<std::int32_t>(q.ne[2]);
    if (out.numel() != q.numel()) fail(op, "out must be shaped as q");
    if (batch < 1 || t % batch != 0 || counts.dtype != DType::I32 || counts.numel() != t ||
        indices.dtype != DType::I32 || t == 0 || indices.numel() % t != 0) {
        fail(op, "indices must be I32 [top_k, T] and counts I32 [T]");
    }
    if (kv.window != 0) fail(op, "the layer must be a full layer");
    const detail::Gemma4KvBinding binding = detail::gemma4_kv_binding(kv, kAttnDim, 1, op);
    const auto top_k                      = static_cast<std::int32_t>(indices.numel() / t);
    const int splits                      = attention_splits(t);
    auto scope                            = workspace.scope();
    float* partial                        = nullptr;
    if (splits > 1) {
        partial = static_cast<float*>(
            workspace.alloc(DType::FP32, {(2 + kAttnDim) * heads, splits, t}).data);
    }
    auto* kernel = heads > kAttnMaxHeads - kAttnThreads / 32
                       ? (binding.fp8 ? sparse_attention_kernel<true, true>
                                      : sparse_attention_kernel<false, true>)
                       : (binding.fp8 ? sparse_attention_kernel<true, false>
                                      : sparse_attention_kernel<false, false>);
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if (binding.fp8 && top_k >= 512 &&
        ((reinterpret_cast<std::uintptr_t>(kv.k.data) |
          reinterpret_cast<std::uintptr_t>(kv.v.data)) &
         15U) == 0) {
        kernel = heads > kAttnMaxHeads - kAttnThreads / 32
                     ? sparse_attention_kernel<true, true, true>
                     : sparse_attention_kernel<true, false, true>;
    }
#endif
    kernel<<<dim3(splits, t), kAttnThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), heads, t / batch, binding.address, kv.k.data,
        kv.v.data, binding.fp8 ? static_cast<const float*>(kv.k_scale.data) : nullptr,
        binding.fp8 ? static_cast<const float*>(kv.v_scale.data) : nullptr,
        static_cast<const std::int32_t*>(indices.data),
        static_cast<const std::int32_t*>(counts.data), top_k, scale,
        static_cast<__nv_bfloat16*>(out.data), partial);
    CUDA_CHECK(cudaGetLastError());
    if (splits > 1) {
        if (splits == 16 && heads > 1) {
            combine_sixteen_kernel<<<dim3(t, heads), 128, 0, stream>>>(
                partial, heads, static_cast<__nv_bfloat16*>(out.data));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (heads > 1 && (reinterpret_cast<std::uintptr_t>(partial) & 7u) == 0) {
            const auto fold = splits <= 2   ? combine_local_kernel<2>
                              : splits <= 4 ? combine_local_kernel<4>
                              : splits <= 8 ? combine_local_kernel<8>
                                            : combine_local_kernel<15>;
            fold<<<dim3(t, heads), 128, 0, stream>>>(partial, splits, heads,
                                                     static_cast<__nv_bfloat16*>(out.data));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        const auto reduce = heads == 1 ? combine_kernel<false> : combine_kernel<true>;
        reduce<<<dim3(t, heads), kAttnDim, 0, stream>>>(partial, splits, heads,
                                                        static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninferno::ops
