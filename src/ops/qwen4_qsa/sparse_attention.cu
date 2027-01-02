// ninferno::ops - Qwen4 QSA union-sparse attention (decode, verify and prefill). INT8
// KV takes the row kernel (row_attention.cuh) from sm_80 on.
//
// The rows of a sequence are taken in groups of at most 16 (one group for W <= 16). One CTA per
// (KV head, split, group) streams a contiguous run of the group's union of attended 4-key blocks,
// 8 blocks (32 keys) a tile, once for all the group's rows: the scores of row t at block j are
// kept when bit t of the block's row mask is set and the key is at or before the row's rank.
// Splits store unnormalized FP32 partials and a merge kernel combines them; with one split a
// group (many groups: prefill) the CTA normalizes and writes the output itself. Under the invariant
// route profile every row is a group of its own (kInvariantSplits).
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/qwen4_qsa.h"
#include "ninferno/ops/sigmoid_mul.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/per_device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/tensor_checks.h"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/append/launch.h"
#include "ops/kv_cache/append/packet.cuh"
#include "ops/qwen4_qsa/row_attention.h"
#include "ops/qwen4_qsa/rows.h"
#include "ops/qwen4_qsa/sparse_attention.h"
#include "ops/qwen4_qsa/sparse_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace detail::qsa {
namespace {

constexpr int kHeadDim = 256;
constexpr int kKvHeads = 2;

// The query heads a KV head serves: 8 (Qwen4-35B-A3B's 16 heads) or 12 (Qwen3.8-Flash-Next's 24).
// The kernel's MMA rows are a tile's (token, head) pairs in order, row = token * Group + head, 16
// a row group: at Group 8 a row group is two tokens' heads, at 12 the tokens straddle row groups.
constexpr bool supported_group(int group) { return group == 8 || group == 12; }
constexpr int kTileBlocks   = 8;
constexpr int kTileKeys     = kTileBlocks * kPool; // 32
constexpr int kPrefillGroup = 8;                   // rows a group when W > 16
// Under the invariant route profile (--activations exact) a row is a group of its own, its blocks
// in this many splits whatever the call's width, batch, key capacity and card: its tiles, and so
// its bytes, then follow its own selection alone. A launch takes this many rows, so that their
// partials (up to 24 heads x 16 splits x 1 KiB a row) stay within 24 MiB in a prefill chunk of any
// width.
constexpr int kInvariantSplits = 16;
constexpr int kInvariantRows   = 64;

struct Partials {
    float* acc;     // [256, 16, W, S, B]
    float* maximum; // [16, W, S, B], log2 units
    float* sum;     // [16, W, S, B]
};

// The selection's row bitmaps (I32 [words, W, B]); each CTA forms the union of its sequence's rows
// from them, and the CTA of split 0, KV head 0 stores its size for the merge.
struct UnionView {
    const std::uint32_t* row_blocks;
    std::int32_t* count; // [groups]
    int words;
};

constexpr int kMaxThreads = 256;

// Exclusive scan of one int per thread over a block of Threads threads; also the total.
template <int Threads>
__device__ __forceinline__ int block_exclusive_scan(int x, int* warp_totals, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inclusive = x;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffU, inclusive, o);
        if (lane >= o) inclusive += y;
    }
    if (lane == 31) warp_totals[warp] = inclusive;
    __syncthreads();
    int before = 0;
    total      = 0;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) {
        if (w < warp) before += warp_totals[w];
        total += warp_totals[w];
    }
    __syncthreads();
    return before + inclusive - x;
}

// The split law, shared by the kernel and the merge. A split's partials are V x 16 KB (16 heads,
// FP32) against 32 KB of KV a tile, so from V = 3 a split takes at least max(4, V / 2) tiles: the
// partials stay at most the KV bytes. Measured on the RTX 4070 Ti (8K / 32K, BF16): T 4 and T 8
// both fastest at 4 tiles (T 8: 1 tile 54 us, 4 tiles 42 us, 8 tiles 43 us).
struct SplitRange {
    int live_splits, begin, end;
};

__device__ __forceinline__ SplitRange split_range(int union_count, int live, int split_cap,
                                                  int split) {
    const int tiles = (union_count + kTileBlocks - 1) / kTileBlocks;
    if (tiles == 0) return {0, 0, 0};
    const int min_tiles = live <= 2 ? 1 : max(4, live / 2);
    const int splits    = min(split_cap, (tiles + min_tiles - 1) / min_tiles);
    const int per       = (tiles + splits - 1) / splits;
    const int begin     = split * per;
    return {splits, begin, min(tiles, begin + per)};
}

// q in the cache's Hadamard basis for FP8 / INT8 K rows: R q = H q / 16 (H the 256-point
// Walsh-Hadamard matrix), rounded to BF16. Grid (heads, W, B), one warp per row.
__global__ void __launch_bounds__(32)
    qsa_rotate_query_kernel(const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ out) {
    const std::int64_t row =
        (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    // Preserve all eight butterfly stages. The first five exchange lanes and
    // the final three exchange the eight registers held by one lane.
    const int lane = threadIdx.x;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(q[row * kHeadDim + i * 32 + lane]);
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(kFullWarpMask, x[i], stride);
            x[i]              = (lane & stride) ? other - x[i] : x[i] + other;
        }
    }
#pragma unroll
    for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & step) == 0) {
                const float a = x[i], b = x[i + step];
                x[i]        = a + b;
                x[i + step] = a - b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        out[row * kHeadDim + i * 32 + lane] = __float2bfloat16_rn(x[i] * 0.0625F);
}

// Adjacent packets make the first three butterfly axes local. The other
// five keep their order across lanes. The destination is workspace-aligned.
__global__ void __launch_bounds__(128)
    qsa_packet_query_kernel(const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ out) {
    const std::int64_t row =
        ((static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
         blockIdx.x) *
            4 +
        (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    float x[8];
    load_cache_packet(q + row * kHeadDim, lane, x);
#pragma unroll
    for (int step = 1; step <= 4; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & step) == 0) {
                const float a = x[i], b = x[i + step];
                x[i]        = __fadd_rn(a, b);
                x[i + step] = __fsub_rn(a, b);
            }
        }
    }
    // A sign flip is exact, so only the sum rounds in either form.
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float side = (lane & step) ? -1.0F : 1.0F;
#pragma unroll
        for (float& a : x) {
            const float peer = __shfl_xor_sync(kFullWarpMask, a, step);
            a                = __fmaf_rn(side, a, peer);
        }
    }
#pragma unroll
    for (float& a : x) a = __fmul_rn(a, 0x1p-4f);
    alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) pairs[j] = __floats2bfloat162_rn(x[2 * j], x[2 * j + 1]);
    store_vec(out + row * kHeadDim + 8 * lane, load_vec<uint4>(pairs));
}

// K/V tile stages: two on cp.async builds (the next tile lands while this one computes), one on
// sm_70/75 (synchronous copies; Turing's 64 KB of shared memory a block).
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 80
inline constexpr int kStages = 1;
#else
inline constexpr int kStages = 2;
#endif
// The tile metadata (block, row mask, page) of this many tiles is staged at once, in a ring of
// two chunks (the next chunk lands while the last tile of this one still reads its own).
inline constexpr int kMetaTiles = 32;
// In a pair each row contributes at most the selected pools and one tail. Its complete list
// fits beside both K/V stages, so there is no need to scan the bitmaps again between tiles.
inline constexpr int kPairTiles = (2 * (kTopPools + 1) + kTileBlocks - 1) / kTileBlocks;

template <bool Pair>
inline constexpr int kMetaSlots = (Pair ? kPairTiles : 2 * kMetaTiles) * kTileBlocks;

// Raw-staged codecs (FP8, INT8) decode into one tile stage from kStages raw stages; BF16 copies
// into kStages tile stages.
template <class Codec>
__host__ __device__ constexpr int raw_bytes() {
    if constexpr (Codec::kRaw)
        return static_cast<int>(sizeof(typename Codec::Raw));
    else
        return 0;
}

template <class Codec>
__host__ __device__ constexpr int tile_stages() {
    return Codec::kRaw ? 1 : kStages;
}

template <class Codec, bool Pair = false>
__host__ __device__ constexpr int sparse_shared_bytes() {
    return tile_stages<Codec>() * kTileKeys * kHeadDim * 4 + kStages * raw_bytes<Codec>() +
           3 * kMetaSlots<Pair> * 4 +
           tile_stages<Codec>() * static_cast<int>(sizeof(typename Codec::Shared));
}

// The non-invariant 16-head call has one group of at most eight rows.
// At most 129 splits have work: two rows give ceil(2 * 513 / 8),
// and 3..8 rows take at least four tiles per split.
constexpr int kUnionLimit = (2 * (kTopPools + 1) + kTileBlocks - 1) / kTileBlocks;

__device__ __forceinline__ float* union_list(Partials p, int stride) {
    static_assert(3 * (kTopPools + 1) <= 16 * kHeadDim);
    return p.acc + kUnionLimit * stride * 16 * kHeadDim;
}

__global__ void __launch_bounds__(1024)
    qsa_union_list(RowsView rows, UnionView u, Partials p, const std::int32_t* tables,
                   int table_stride) {
    constexpr int threads = 1024;
    const int tid = threadIdx.x, live = live_rows(rows, 0);
    const int words = live ? ((rows.positions[0] + live) / kPool + 32) / 32 : 0;
    const int per   = (words + threads - 1) / threads;
    const int first = tid * per, last = min(words, first + per);
    const auto load = [&](int i, int w) { return __ldg(u.row_blocks + i * u.words + w); };
    __shared__ int totals[threads / 32];
    int own = 0;
    for (int w = first; w < last; ++w) {
        unsigned x = 0;
        for (int i = 0; i < live; ++i) x |= load(i, w);
        own += __popc(x);
    }
    int total = 0;
    int pos   = block_exclusive_scan<threads>(own, totals, total);
    if (!tid) u.count[0] = total;
    if (!own) return;
    const auto* table = tables + std::int64_t(rows.table_rows[0]) * table_stride;
    auto* out         = union_list(p, rows.width);
    for (int w = first; w < last; ++w) {
        unsigned bits[8], x = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            bits[i] = i < live ? load(i, w) : 0;
            x |= bits[i];
        }
        while (x) {
            const int bit = __ffs(x) - 1, j = w * 32 + bit;
            unsigned mask = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) mask |= ((bits[i] >> bit) & 1U) << i;
            out[3 * pos]     = __int_as_float(j);
            out[3 * pos + 1] = __int_as_float(__ldg(table + j / kPagePools));
            out[3 * pos + 2] = __uint_as_float(mask);
            ++pos;
            x &= x - 1;
        }
    }
}

template <int Group, int RowGroups, int WarpsD, class Codec, bool Pair = false, bool Listed = false>
__global__ void __launch_bounds__(RowGroups* WarpsD * 32)
    qsa_sparse_kernel(const __nv_bfloat16* __restrict__ q, Codec codec, RowsView rows,
                      UnionView uni, int split_cap, Partials partials, float scale_log2,
                      const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ direct) {
    constexpr int kGroup = Group, kQueryHeads = Group * kKvHeads;
    constexpr int Warps = RowGroups * WarpsD, Threads = Warps * 32;
    constexpr int DCols = kHeadDim / WarpsD, PVNt = DCols / 8;
    constexpr int QKNt = kTileKeys / 8, QKKs = kHeadDim / 16, PVKs = kTileKeys / 16;
    constexpr bool kQInRegisters = WarpsD >= 2;
    using Shared                 = typename Codec::Shared;
    extern __shared__ __align__(128) unsigned char sparse_smem[];
    // Stage st: K [32][256] BF16 then V [32][256] FP16, 32 KB contiguous.
    constexpr int kStageBytes = kTileKeys * kHeadDim * 4;
    const auto k_at           = [&](int st) {
        return reinterpret_cast<__nv_bfloat16*>(sparse_smem + st * kStageBytes);
    };
    const auto v_at = [&](int st) {
        return reinterpret_cast<__half*>(sparse_smem + st * kStageBytes + kStageBytes / 2);
    };
    constexpr int kTileStages = tile_stages<Codec>();
    constexpr int kRawBytes   = raw_bytes<Codec>();
    unsigned char* raw_base   = sparse_smem + kTileStages * kStageBytes;
    auto* block_m             = reinterpret_cast<int*>(raw_base + kStages * kRawBytes);
    auto* page_m              = block_m + kMetaSlots<Pair>;
    auto* mask_m              = reinterpret_cast<std::uint32_t*>(page_m + kMetaSlots<Pair>);
    auto* codec_s             = reinterpret_cast<Shared*>(mask_m + kMetaSlots<Pair>);

    const int kvh = blockIdx.x, split = blockIdx.y, z = blockIdx.z; // z: the launch's group
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, lid = lane & 3;
    const RowTile group = row_tile(rows, rows.first_group + z);
    const int b = group.b, live = group.live;
    const int stride        = row_tile_stride(rows.width, rows.group);
    const std::int64_t col0 = group.column;
    const int first         = rows.positions[col0];

    // The union of the rows' blocks: thread t owns the bitmap words [w0, w1) of the sequence (up to
    // the last live row's tail block); the words are OR-ed over the live rows.
    __shared__ int warp_totals[Threads / 32];
    const std::uint32_t* bits = uni.row_blocks + col0 * uni.words;
    const int n_words         = live > 0 ? ((first + live) / kPool + 32) / 32 : 0;
    const int per             = (n_words + Threads - 1) / Threads;
    const int w0 = min(n_words, tid * per), w1 = min(n_words, w0 + per);
    const auto union_word = [&](int w) {
        std::uint32_t u = 0;
        for (int i = 0; i < live; ++i)
            u |= __ldg(bits + static_cast<std::int64_t>(i) * uni.words + w);
        return u;
    };
    int own = 0;
    if constexpr (!Listed)
        for (int w = w0; w < w1; ++w) own += __popc(union_word(w));
    int count            = 0;
    const int own_offset = Listed ? 0 : block_exclusive_scan<Threads>(own, warp_totals, count);
    if constexpr (Listed) count = uni.count[z];
    if (!Listed && !Pair && kvh == 0 && split == 0 && tid == 0) uni.count[z] = count;
    const auto range =
        Pair ? SplitRange{1, 0, min(kPairTiles, (count + kTileBlocks - 1) / kTileBlocks)}
             : split_range(count, live, split_cap, split);
    if (range.begin >= range.end) {
        if (Pair || direct) // no live row: zeros
            for (int e = tid; e < group.rows * kGroup * kHeadDim; e += Threads)
                direct[((col0 + e / (kGroup * kHeadDim)) * kQueryHeads + kvh * kGroup) * kHeadDim +
                       e % (kGroup * kHeadDim)] = __float2bfloat16_rn(0.0F);
        return;
    }
    const std::int32_t* table =
        codec.tables + static_cast<std::int64_t>(rows.table_rows[b]) * codec.table_stride;

    // A pair takes its whole union in one chunk. Other calls alternate chunks of the ring.
    constexpr int kChunkTiles = Pair ? kPairTiles : kMetaTiles;
    const auto meta_at        = [&](int tile) {
        return Pair ? tile * kTileBlocks : (tile - range.begin) % (2 * kMetaTiles) * kTileBlocks;
    };
    const auto stage_metadata = [&](int from) {
        if constexpr (Listed) {
            static_assert(Group == 8 && !Pair);
            const int begin  = from * kTileBlocks;
            const int limit  = min(count, range.end * kTileBlocks);
            const auto* base = union_list(partials, stride);
            // Each listed split has at most four tiles (min_tiles).
            for (int i = tid; i < (range.end - from) * kTileBlocks; i += Threads) {
                const int at = begin + i;
                block_m[i]   = at < limit ? __float_as_int(base[3 * at]) : -1;
                page_m[i]    = at < limit ? __float_as_int(base[3 * at + 1]) : 0;
                mask_m[i]    = at < limit ? __float_as_uint(base[3 * at + 2]) : 0;
            }
            __syncthreads();
            return;
        }
        for (int e = tid; e < kChunkTiles * kTileBlocks; e += Threads) {
            block_m[meta_at(from) + e] = -1;
            mask_m[meta_at(from) + e]  = 0U;
        }
        __syncthreads();
        // The union entries [lo, hi), in block order, from each thread's own words.
        const int lo = from * kTileBlocks;
        const int hi = min(count, min(from + kChunkTiles, range.end) * kTileBlocks);
        int rank     = own_offset;
        for (int w = w0; w < w1 && rank < hi; ++w) {
            std::uint32_t row_words[Pair ? 2 : kQwen4QsaMaxSparseRows];
            std::uint32_t u = 0;
            const int n     = Pair ? 2 : live;
            for (int i = 0; i < n; ++i) {
                row_words[i] =
                    i < live ? __ldg(bits + static_cast<std::int64_t>(i) * uni.words + w) : 0U;
                u |= row_words[i];
            }
            if (rank + __popc(u) <= lo) {
                rank += __popc(u);
                continue;
            }
            while (u && rank < hi) {
                const int bit = __ffs(u) - 1;
                u &= u - 1;
                if (rank >= lo) {
                    const int j        = w * 32 + bit;
                    const int slot     = meta_at(from) + rank - lo;
                    std::uint32_t mask = 0;
                    for (int i = 0; i < n; ++i) mask |= ((row_words[i] >> bit) & 1U) << i;
                    block_m[slot] = j;
                    page_m[slot]  = __ldg(table + j / kPagePools);
                    mask_m[slot]  = mask;
                }
                ++rank;
            }
        }
        __syncthreads();
    };
    const auto issue = [&](int tile) {
        const int stage = (tile - range.begin) % kStages;
        if constexpr (Codec::kRaw)
            codec.issue_raw(*reinterpret_cast<typename Codec::Raw*>(raw_base + stage * kRawBytes),
                            block_m + meta_at(tile), page_m + meta_at(tile), kvh, tid, Threads,
                            first + live - 1);
        else
            codec.issue(codec_s[stage], k_at(stage), v_at(stage), block_m + meta_at(tile),
                        page_m + meta_at(tile), kvh, tid, Threads, first + live - 1);
        cp_commit();
    };
    // Q staged through the second tile stage when it fits there (W <= 8 on cp.async builds): one
    // coalesced copy and ldmatrix instead of 64 scattered 4-byte loads a lane.
    constexpr bool kStageQ =
        kQInRegisters && kTileStages == 2 && RowGroups * 16 * kHeadDim * 2 <= kStageBytes;
    if constexpr (kStageQ) {
        auto* q_s = k_at(1);
        for (int c = tid; c < RowGroups * 16 * (kHeadDim / 8); c += Threads) {
            const int row = c / (kHeadDim / 8), d = c % (kHeadDim / 8) * 8;
            const int token = row / kGroup;
            if (token < live)
                cp_async<16>(
                    q_s + tile_offset(row, d),
                    q + ((col0 + token) * kQueryHeads + kvh * kGroup + row % kGroup) * kHeadDim +
                        d);
            else
                store_vec(q_s + tile_offset(row, d), make_int4(0, 0, 0, 0));
        }
        cp_commit();
    }
    stage_metadata(range.begin);
    issue(range.begin);

    // Q while the first tile is in flight.
    // A lane's two MMA rows (gid and gid + 8 of its row group): their token and head.
    const int rg = warp / WarpsD, wd = warp % WarpsD, d0 = wd * DCols;
    const int tok[2]       = {(16 * rg + gid) / kGroup, (16 * rg + gid + 8) / kGroup};
    const int head[2]      = {(16 * rg + gid) % kGroup, (16 * rg + gid + 8) % kGroup};
    const bool tok_live[2] = {tok[0] < live, tok[1] < live};
    const __nv_bfloat16* qrow[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
        qrow[j] = q + ((col0 + tok[j]) * kQueryHeads + kvh * kGroup + head[j]) * kHeadDim;
    const auto load_qa = [&](int k, unsigned (&a)[4]) {
        const int d = k * 16 + 2 * lid;
        a[0]        = tok_live[0] ? __ldg(reinterpret_cast<const unsigned*>(qrow[0] + d)) : 0U;
        a[1]        = tok_live[1] ? __ldg(reinterpret_cast<const unsigned*>(qrow[1] + d)) : 0U;
        a[2]        = tok_live[0] ? __ldg(reinterpret_cast<const unsigned*>(qrow[0] + d + 8)) : 0U;
        a[3]        = tok_live[1] ? __ldg(reinterpret_cast<const unsigned*>(qrow[1] + d + 8)) : 0U;
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = mma_a_bf16(a[i]);
    };
    [[maybe_unused]] unsigned qf[kQInRegisters ? QKKs : 1][4];
    if constexpr (kStageQ) {
        cp_wait<1>(); // Q, not the first tile
        __syncthreads();
        const auto* q_s = k_at(1);
        const int a_row = rg * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            const int d = k * 16 + (lane >> 4) * 8;
            ldmatrix_x4(qf[k][0], qf[k][1], qf[k][2], qf[k][3],
                        smem_addr(q_s + tile_offset(a_row, d)));
#pragma unroll
            for (int i = 0; i < 4; ++i) qf[k][i] = mma_a_bf16(qf[k][i]);
        }
        __syncthreads(); // stage 1 is the next tile's
    } else if constexpr (kQInRegisters) {
#pragma unroll
        for (int k = 0; k < QKKs; ++k) load_qa(k, qf[k]);
    }

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    float row_max[2] = {-INFINITY, -INFINITY}, row_sum[2] = {0.0F, 0.0F};
    const int last_rank[2] = {first + tok[0], first + tok[1]};

    for (int tile = range.begin; tile < range.end; ++tile) {
        const int stage = Codec::kRaw ? 0 : (tile - range.begin) % kStages;
        const bool next = tile + 1 < range.end;
        if (!Pair && next && (tile + 1 - range.begin) % kMetaTiles == 0) stage_metadata(tile + 1);
        if constexpr (kStages > 1) {
            if (next) issue(tile + 1);
            if (next)
                cp_wait<1>();
            else
                cp_wait<0>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        if constexpr (Codec::kRaw) {
            codec.convert(*reinterpret_cast<const typename Codec::Raw*>(
                              raw_base + (tile - range.begin) % kStages * kRawBytes),
                          codec_s[0], k_at(0), v_at(0), tid, Threads);
            __syncthreads();
        }
        const __nv_bfloat16* k_s    = k_at(stage);
        const __half* v_s           = v_at(stage);
        const int* block_s          = block_m + meta_at(tile);
        const std::uint32_t* mask_s = mask_m + meta_at(tile);

        float s[QKNt][4];
#pragma unroll
        for (int n = 0; n < QKNt; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0F;
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            unsigned a[4];
            if constexpr (kQInRegisters) {
                a[0] = qf[k][0];
                a[1] = qf[k][1];
                a[2] = qf[k][2];
                a[3] = qf[k][3];
            } else {
                load_qa(k, a);
            }
#pragma unroll
            for (int n = 0; n < QKNt; ++n) {
                unsigned bf[2];
                const int row = n * 8 + (lane & 7);
                const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(bf[0], bf[1], smem_addr(k_s + tile_offset(row, d)));
                mma_bf16_prepared(s[n][0], s[n][1], s[n][2], s[n][3], a[0], a[1], a[2], a[3], bf[0],
                                  bf[1]);
            }
        }
        float tile_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < QKNt; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = n * 8 + 2 * lid + (e & 1), blk = key / kPool, half = e >> 1;
                const int rank  = block_s[blk] * kPool + (key & (kPool - 1));
                const bool keep = ((mask_s[blk] >> tok[half]) & 1U) && rank <= last_rank[half];
                s[n][e] = keep ? s[n][e] * codec.score_scale(codec_s[stage], key) : -INFINITY;
                tile_max[half] = fmaxf(tile_max[half], s[n][e]);
            }
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float m = fmaxf(row_max[h], warp_max<4>(tile_max[h]));
            alpha[h]      = m == -INFINITY ? 1.0F : exp2_approx((row_max[h] - m) * scale_log2);
            row_max[h]    = m;
        }
        unsigned pf[PVKs][4];
        float tile_sum[2] = {0.0F, 0.0F};
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
            float p[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                p[e] =
                    s[n][e] == -INFINITY ? 0.0F : exp2_approx((s[n][e] - row_max[h]) * scale_log2);
                tile_sum[h] += p[e];
            }
            pf[n / 2][(n % 2) * 2]     = pack_f16x2(p[0], p[1]);
            pf[n / 2][(n % 2) * 2 + 1] = pack_f16x2(p[2], p[3]);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) row_sum[h] = row_sum[h] * alpha[h] + tile_sum[h];
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha[0];
            acc[n][1] *= alpha[0];
            acc[n][2] *= alpha[1];
            acc[n][3] *= alpha[1];
        }
#pragma unroll
        for (int n = 0; n < PVNt; ++n)
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned vf[2];
                const int row = k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                ldmatrix_x2_t(vf[0], vf[1], smem_addr(v_s + tile_offset(row, d0 + n * 8)));
                mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0], pf[k][1], pf[k][2],
                        pf[k][3], vf[0], vf[1]);
            }
        __syncthreads();
        if constexpr (kStages == 1) {
            if (next) issue(tile + 1);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        row_sum[h] = warp_sum<4>(row_sum[h]);
        if (Pair || direct) {
            // One split a group: the output written here (inert rows zero), no merge.
            if (tok[h] >= group.rows) continue;
            const float inv = tok[h] < live && row_sum[h] > 0.0F ? 1.0F / row_sum[h] : 0.0F;
            const std::int64_t o =
                ((col0 + tok[h]) * kQueryHeads + kvh * kGroup + head[h]) * kHeadDim + d0 + 2 * lid;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                float y0 = acc[n][2 * h] * inv, y1 = acc[n][2 * h + 1] * inv;
                if (!Pair && gate) {
                    y0 *= 1.0F / (1.0F + expf(-__bfloat162float(gate[o + n * 8])));
                    y1 *= 1.0F / (1.0F + expf(-__bfloat162float(gate[o + n * 8 + 1])));
                }
                *reinterpret_cast<__nv_bfloat162*>(direct + o + n * 8) =
                    __floats2bfloat162_rn(y0, y1);
            }
            continue;
        }
        if (tok[h] >= stride) continue;
        const std::int64_t pr =
            ((static_cast<std::int64_t>(z) * split_cap + split) * stride + tok[h]) * kQueryHeads +
            kvh * kGroup + head[h];
        float* out = partials.acc + pr * kHeadDim + d0 + 2 * lid;
#pragma unroll
        for (int n = 0; n < PVNt; ++n)
            *reinterpret_cast<float2*>(out + n * 8) = make_float2(acc[n][2 * h], acc[n][2 * h + 1]);
        if (wd == 0 && lid == 0) {
            partials.maximum[pr] = row_max[h] == -INFINITY ? -INFINITY : row_max[h] * scale_log2;
            partials.sum[pr]     = row_sum[h];
        }
    }
}

// Grid (heads, W, B), or (heads, groups) for a launch of single-row groups; 256 threads: one output
// column.
template <bool Short>
__device__ __forceinline__ void
qsa_merge_partials(Partials partials, RowsView rows, UnionView uni, int split_cap,
                   const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out) {
    const int width = rows.width, row = rows.first_group + blockIdx.z * width + blockIdx.y;
    const int h = blockIdx.x, i = row % width, b = row / width, d = threadIdx.x;
    const int kQueryHeads = gridDim.x, live_all = live_rows(rows, b);
    const int stride = row_tile_stride(width, rows.group), t = i / stride, li = i % stride;
    const int z    = b * row_tiles(width, rows.group) + t - rows.first_group;
    const int live = min(stride, live_all - t * stride);
    const std::int64_t o =
        ((static_cast<std::int64_t>(b) * width + i) * kQueryHeads + h) * kHeadDim + d;
    if (i >= live_all) {
        out[o] = __float2bfloat16_rn(0.0F);
        return;
    }
    // The splits' weights once in shared memory (at most kHeadDim splits), then the columns.
    __shared__ float weight[kHeadDim];
    const int splits = split_range(uni.count[z], live, split_cap, 0).live_splits;
    const std::int64_t row0 =
        (static_cast<std::int64_t>(z) * split_cap * stride + li) * kQueryHeads + h;
    const std::int64_t split_stride = static_cast<std::int64_t>(stride) * kQueryHeads;
    float den, num;
    // Short verification grids can reserve several splits even when the
    // live union has only one. Its sole weight is one for a finite maximum.
    if (Short && splits == 1) {
        const float l = partials.sum[row0];
        den           = isfinite(partials.maximum[row0]) ? l : 0.0F;
        num           = 0.0F + partials.acc[row0 * kHeadDim + d];
    } else {
        float m = -INFINITY, l = 0.0F;
        if (d < splits) {
            const auto r = split_range(uni.count[z], live, split_cap, d);
            if (r.begin < r.end) {
                const auto idx = row0 + d * split_stride;
                if constexpr (Short) {
                    const float m0 = partials.maximum[idx];
                    l              = partials.sum[idx];
                    if (l > 0.0F) m = m0;
                } else {
                    l = partials.sum[idx];
                    if (l > 0.0F) m = partials.maximum[idx];
                }
            }
        }
        // For a short reduction the first warp has every valid term.
        // Larger reductions publish one maximum per warp in separate storage.
        float top = warp_max(m);
        if (splits > 32) {
            __shared__ float maxima[kHeadDim / 32];
            if ((d & 31) == 0) maxima[d >> 5] = top;
            __syncthreads();
            top = -INFINITY;
#pragma unroll
            for (int w = 0; w < kHeadDim / 32; ++w) top = fmaxf(top, maxima[w]);
        }
        const float wgt = l > 0.0F ? exp2f(m - top) : 0.0F;
        __shared__ float den_parts[kHeadDim];
        den_parts[d] = wgt * l;
        weight[d]    = wgt;
        __syncthreads();
        den = 0.0F;
        num = 0.0F;
        // Every thread forms the denominator from the weights' products in split order.
#pragma unroll 8
        for (int sp = 0; sp < splits; ++sp) {
            // Overlap unconditional loads. Empty splits have zero weight.
            const float a = partials.acc[(row0 + sp * split_stride) * kHeadDim + d];
            const float w = weight[sp];
            num += w != 0.0F ? w * a : 0.0F;
        }
        for (int sp = 0; sp < splits; ++sp) den += den_parts[sp];
    }
    float y = den > 0.0F ? num / den : 0.0F;
    if (gate) y *= 1.0F / (1.0F + expf(-__bfloat162float(gate[o])));
    out[o] = __float2bfloat16_rn(y);
}

__global__ void __launch_bounds__(kHeadDim)
    qsa_sparse_merge_kernel(Partials partials, RowsView rows, UnionView uni, int split_cap,
                            const __nv_bfloat16* __restrict__ gate,
                            __nv_bfloat16* __restrict__ out) {
    qsa_merge_partials<false>(partials, rows, uni, split_cap, gate, out);
}

__global__ void __launch_bounds__(kHeadDim, 4)
    qsa_short_merge_kernel(Partials partials, RowsView rows, UnionView uni, int split_cap,
                           const __nv_bfloat16* __restrict__ gate,
                           __nv_bfloat16* __restrict__ out) {
    qsa_merge_partials<true>(partials, rows, uni, split_cap, gate, out);
}

// Invariant calls hold exactly one row per group, at most 16 partials.
// Reproduce both sequential FP32 sums, including the rounding of the
// weighted denominators before addition. Do not fetch an absent split.
__global__ void __launch_bounds__(128)
    qsa_invariant_merge_kernel(Partials partials, RowsView rows, UnionView uni,
                               const __nv_bfloat16* __restrict__ gate,
                               __nv_bfloat16* __restrict__ out) {
    const int z = blockIdx.y, row = rows.first_group + z, h = blockIdx.x;
    const int heads = gridDim.x, lane = threadIdx.x & 31;
    const auto dst = (static_cast<std::int64_t>(row) * heads + h) * kHeadDim + 2 * threadIdx.x;
    if (rows.valid && row % rows.width >= live_rows(rows, row / rows.width)) {
        out[dst] = out[dst + 1] = __float2bfloat16_rn(0.0F);
        return;
    }
    const int tiles  = (uni.count[z] + kTileBlocks - 1) / kTileBlocks;
    const int per    = max(1, (tiles + kInvariantSplits - 1) / kInvariantSplits);
    const auto first = static_cast<std::int64_t>(z) * kInvariantSplits * heads + h;
    float den = 0.0F, x = 0.0F, y = 0.0F;
    // A one-tile row already has its final weight. Preserve the signed-zero
    // addition used in the short kernel.
    if (tiles == 1) {
        const auto v = load_vec<float2>(partials.acc + first * kHeadDim + 2 * threadIdx.x);
        den          = isfinite(partials.maximum[first]) ? partials.sum[first] : 0.0F;
        x            = 0.0F + v.x;
        y            = 0.0F + v.y;
    } else {
        const auto idx  = first + lane * heads;
        const bool live = lane < kInvariantSplits && lane * per < tiles;
        const float l   = live ? partials.sum[idx] : 0.0F;
        const float m   = l > 0.0F ? partials.maximum[idx] : -INFINITY;
        float2 values[kInvariantSplits]{};
#pragma unroll
        for (int sp = 0; sp < kInvariantSplits; ++sp) {
            if (sp * per < tiles) {
                const auto o = (first + sp * heads) * kHeadDim + 2 * threadIdx.x;
                values[sp]   = load_vec<float2>(partials.acc + o);
            }
        }
        const float top  = warp_max(m);
        const float wgt  = l > 0.0F ? exp2f(m - top) : 0.0F;
        const float part = __fmul_rn(wgt, l);
#pragma unroll
        for (int sp = 0; sp < kInvariantSplits; ++sp) {
            const float w = __shfl_sync(kFullWarpMask, wgt, sp);
            den += __shfl_sync(kFullWarpMask, part, sp);
            x += w != 0.0F ? w * values[sp].x : 0.0F;
            y += w != 0.0F ? w * values[sp].y : 0.0F;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float a = den > 0.0F ? (j ? y : x) / den : 0.0F;
        if (gate) a *= 1.0F / (1.0F + expf(-__bfloat162float(gate[dst + j])));
        out[dst + j] = __float2bfloat16_rn(a);
    }
}

// The last live tile of a union may reserve more split slots than it
// actually writes. Consume only its contiguous prefix of written slots.
template <int Max>
__global__
__launch_bounds__(128) void qsa_union_packet_kernel(Partials p, RowsView rows, UnionView u, int cap,
                                                    const __nv_bfloat16* __restrict__ gate,
                                                    __nv_bfloat16* __restrict__ out) {
    constexpr int Threads = 64, N = 4, heads_per_cta = 2;
    static_assert(kHeadDim == Threads * N);
    const int h     = blockIdx.x * heads_per_cta + threadIdx.x / Threads;
    const int heads = gridDim.x * heads_per_cta;
    const int t = blockIdx.y, b = blockIdx.z, lane = threadIdx.x & 31;
    const int width = rows.width, live = live_rows(rows, b);
    const int row  = threadIdx.x % Threads;
    const auto dst = ((std::int64_t(b) * width + t) * heads + h) * kHeadDim + row * N;
    if (t >= live) {
#pragma unroll
        for (int k = 0; k < N; ++k) out[dst + k] = __float2bfloat16_rn(0.f);
        return;
    }
    const int stride = row_tile_stride(width, rows.group), tile = t / stride;
    const int group         = b * row_tiles(width, rows.group) + tile;
    const std::int64_t step = stride * heads;
    const auto first        = (std::int64_t(group) * cap * stride + t - tile * stride) * heads + h;
    const int count         = u.count[group];
    const auto split        = split_range(count, min(stride, live - tile * stride), cap, 0);
    // Split zero ends at the number of tiles assigned to each split.
    // The final assigned split may be short, the others are empty.
    const int records =
        split.end > 0 ? ((count + kTileBlocks - 1) / kTileBlocks + split.end - 1) / split.end : 0;
    const float l        = lane < records ? p.sum[first + lane * step] : 0.f;
    const float m        = l > 0.f ? p.maximum[first + lane * step] : -INFINITY;
    float values[Max][N] = {};
#pragma unroll
    for (int r = 0; r < Max; ++r)
        if (r < records) {
            auto src     = p.acc + (first + r * step) * kHeadDim + row * N;
            const auto v = load_vec<float4>(src);
            values[r][0] = v.x;
            values[r][1] = v.y;
            values[r][2] = v.z;
            values[r][3] = v.w;
        }
    const float top  = warp_max(m);
    const float w    = l > 0.f ? exp2f(m - top) : 0.f;
    const float term = __fmul_rn(w, l);
    float den = 0.f, num[N] = {};
#pragma unroll
    for (int r = 0; r < Max; ++r) {
        if (r >= records) break;
        float wt = __shfl_sync(0xffffffffU, w, r);
        den += __shfl_sync(0xffffffffU, term, r);
#pragma unroll
        for (int j = 0; j < N; ++j) num[j] += wt != 0.f ? wt * values[r][j] : 0.f;
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float x = den > 0.f ? num[j] / den : 0.f;
        if (gate) x *= 1.f / (1.f + expf(-__bfloat162float(gate[dst + j])));
        out[dst + j] = __float2bfloat16_rn(x);
    }
}

int split_capacity(int max_keys, int batch, DeviceExecutionView execution) {
    if (invariant_routes_active()) return kInvariantSplits;
    const auto extent   = selection_extent(max_keys);
    const int max_tiles = (extent.blocks + kTileBlocks - 1) / kTileBlocks;
    const int sms       = std::max(1, execution.multiprocessor_count);
    // Four CTAs an SM: a split streams few tiles and waits on each; CTAs hide the latency.
    const int target = (4 * sms + batch * kKvHeads - 1) / (batch * kKvHeads);
    return std::clamp(target, 1, std::min(kHeadDim, std::max(1, max_tiles))); // merge: <= 256
}

template <int Group, class Codec>
void launch_sparse(const __nv_bfloat16* qp, Codec codec, RowsView rows, UnionView uni,
                   int split_cap, int groups, int max_keys, Partials partials, float scale_log2,
                   const __nv_bfloat16* gate, __nv_bfloat16* direct, cudaStream_t stream) {
    const int stride = row_tile_stride(rows.width, rows.group);
    const dim3 grid(kKvHeads, split_cap, groups);
    const auto launch = [&]<int RowGroups, int WarpsD>() {
        constexpr int bytes = sparse_shared_bytes<Codec>();
        static_assert(bytes <= 99 * 1024);
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH == 120
        if constexpr (Group == 8 && RowGroups <= 4) {
            if (max_keys >= 131072 && max_keys <= 524288 && rows.width <= 8 && rows.batch == 1 &&
                groups == 1 && rows.first_group == 0 && stride == rows.width &&
                split_cap > kUnionLimit) {
                static constexpr auto listed =
                    qsa_sparse_kernel<Group, RowGroups, WarpsD, Codec, false, true>;
                if constexpr (bytes > 48 * 1024) {
                    static ::ninferno::PerDevice<bool> status;
                    ::ninferno::allow_dynamic_smem(status, listed, bytes);
                }
                qsa_union_list<<<1, 1024, 0, stream>>>(rows, uni, partials, codec.tables,
                                                       codec.table_stride);
                CUDA_CHECK(cudaGetLastError());
                const int splits = rows.width == 1 ? kUnionLimit / 2 + 1 : kUnionLimit;
                listed<<<dim3(kKvHeads, splits), RowGroups * WarpsD * 32, bytes, stream>>>(
                    qp, codec, rows, uni, split_cap, partials, scale_log2, gate, direct);
                return;
            }
        }
#else
        (void)max_keys;
#endif
        static constexpr auto kernel = qsa_sparse_kernel<Group, RowGroups, WarpsD, Codec>;
        if constexpr (bytes > 48 * 1024) {
            static ::ninferno::PerDevice<bool> status;
            ::ninferno::allow_dynamic_smem(status, kernel, bytes);
        }
        kernel<<<grid, RowGroups * WarpsD * 32, bytes, stream>>>(
            qp, codec, rows, uni, split_cap, partials, scale_log2, gate, direct);
    };
    // Row groups: the tile's stride x Group MMA rows in 16s (Group 8: 1 / 2 / 4 / 8; 12: 2 / 3 /
    // 6 / 12, which leaves a part of the last row group empty).
    if constexpr (Group == 8) {
        if (stride <= 2)
            launch.template operator()<1, 4>();
        else if (stride <= 4)
            launch.template operator()<2, 2>();
        else if (stride <= 8)
            launch.template operator()<4, 2>();
        else
            launch.template operator()<8, 1>();
    } else {
        if (stride <= 1)
            launch.template operator()<1, 4>();
        else if (stride <= 2)
            launch.template operator()<2, 2>();
        else if (stride <= 4)
            launch.template operator()<3, 2>();
        else if (stride <= 8)
            launch.template operator()<6, 1>();
        else
            launch.template operator()<12, 1>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace
} // namespace detail::qsa

namespace detail::qsa {

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
void bf16_pair_attention_cached(const Tensor& q, RowsView rows, SelectionView selection,
                                const PagedKVBatchLayerView& cache, Tensor& out,
                                cudaStream_t stream) {
    constexpr int bytes = sparse_shared_bytes<Bf16Codec, true>();
    static_assert(bytes <= 99 * 1024);
    static constexpr auto kernel = qsa_sparse_kernel<8, 1, 4, Bf16Codec, true>;
    static ::ninferno::PerDevice<bool> status;
    ::ninferno::allow_dynamic_smem(status, kernel, bytes);
    const Bf16Codec codec{static_cast<const std::int32_t*>(cache.block_tables.data),
                          cache.block_tables.ne[0],
                          static_cast<const __nv_bfloat16*>(cache.k_pages.data),
                          static_cast<const __half*>(cache.v_pages.data)};
    const UnionView uni{selection.row_blocks, nullptr, selection.words};
    rows.group       = 2;
    const int groups = rows.batch * row_tiles(rows.width, rows.group);
    for (rows.first_group = 0; rows.first_group < groups; rows.first_group += 65535) {
        const int count = std::min(groups - rows.first_group, 65535);
        kernel<<<dim3(kKvHeads, 1, count), 128, bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), codec, rows, uni, 1, Partials{},
            0.0625F * kLog2E, nullptr, static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
    }
}
#endif

void sparse_attention_cached(const __nv_bfloat16* q, int heads, RowsView r,
                             const std::uint32_t* row_blocks, int words, std::int32_t max_keys,
                             const PagedKVBatchLayerView& cache, WorkspaceArena& workspace,
                             const __nv_bfloat16* gate, __nv_bfloat16* out,
                             DeviceExecutionView execution) {
    const int width = r.width, batch = r.batch, kQueryHeads = heads;
    if (heads % kKvHeads != 0 || !supported_group(heads / kKvHeads))
        throw std::invalid_argument("qwen4 QSA attention: 16 or 24 query heads");
    if (row_attention_takes(cache.storage)) {
        row_attention_cached(q, heads, r, row_blocks, words, cache, workspace, gate, out,
                             execution);
        return;
    }
    // Prefill (W > 16) in groups of 8 rows. Measured on the RTX 4070 Ti, INT8 KV, a 2048-row chunk
    // at 24K keys, rows' indexer queries a shared base plus noise of spread 1.0 / 0.3 / 0.1 (union
    // of 16 rows ~ independent .. correlated): groups of 16 rows 12.2 / 6.2 / 3.7 ms, 8 rows 10.8
    // / 6.2 / 3.9, 4 rows 10.6 / 7.1 / 5.0, 2 rows 11.0 / 9.1 / 7.4 (dense INT8 7.7 ms).
    const bool invariant = invariant_routes_active();
    if (invariant)
        r.group = 1;
    else if (width > kQwen4QsaMaxSparseRows && r.group == 0)
        r.group = kPrefillGroup;
    const int all_groups  = batch * row_tiles(width, r.group),
              tile_stride = row_tile_stride(width, r.group);
    // The groups a launch takes (all of them but in a wide invariant call).
    const int groups = invariant ? std::min(all_groups, kInvariantRows) : all_groups;
    const UnionView uni{
        row_blocks, static_cast<std::int32_t*>(workspace.alloc(DType::I32, {groups}).data), words};
    const std::int32_t split_rows = tile_stride * groups * kQueryHeads;
    int split_cap                 = split_capacity(max_keys, all_groups, execution);
    if (!invariant) { // beside the rotated queries
        split_cap = std::max(splits_in(workspace, split_rows, split_cap,
                                       std::size_t(width) * batch * kQueryHeads * kHeadDim * 2),
                             1);
    }
    const bool direct = split_cap == 1;
    Partials partials{};
    if (!direct) {
        const std::int32_t pr = split_cap * split_rows;
        partials = {static_cast<float*>(workspace.alloc(DType::FP32, {kHeadDim, pr}).data),
                    static_cast<float*>(workspace.alloc(DType::FP32, {pr}).data),
                    static_cast<float*>(workspace.alloc(DType::FP32, {pr}).data)};
    }
    __nv_bfloat16* direct_out = direct ? out : nullptr;
    const float scale_log2    = 0.0625F * kLog2E;
    const int stride          = cache.block_tables.ne[0];
    const auto* tables        = static_cast<const std::int32_t*>(cache.block_tables.data);
    const auto launch         = [&](const __nv_bfloat16* qp, auto codec) {
        for (r.first_group = 0; r.first_group < all_groups; r.first_group += groups) {
            const int count = std::min(groups, all_groups - r.first_group);
            if (heads / kKvHeads == 8)
                launch_sparse<8>(qp, codec, r, uni, split_cap, count, max_keys, partials,
                                 scale_log2, gate, direct_out, execution.stream);
            else
                launch_sparse<12>(qp, codec, r, uni, split_cap, count, max_keys, partials,
                                  scale_log2, gate, direct_out, execution.stream);
            if (direct) continue;
            const dim3 grid =
                invariant ? dim3(kQueryHeads, count) : dim3(kQueryHeads, width, batch);
            if (invariant && width > 8 && split_cap == kInvariantSplits) {
                qsa_invariant_merge_kernel<<<grid, 128, 0, execution.stream>>>(partials, r, uni,
                                                                               gate, out);
                CUDA_CHECK(cudaGetLastError());
                continue;
            }
            if (!invariant && width > kQwen4QsaMaxSparseRows && split_cap <= 16 &&
                aligned_to(partials.acc, 16)) {
                const auto merge = split_cap <= 4   ? qsa_union_packet_kernel<4>
                                   : split_cap <= 8 ? qsa_union_packet_kernel<8>
                                                    : qsa_union_packet_kernel<16>;
                merge<<<dim3(kQueryHeads / 2, width, batch), 128, 0, execution.stream>>>(
                    partials, r, uni, split_cap, gate, out);
                CUDA_CHECK(cudaGetLastError());
                continue;
            }
            // Keep the wide merge's register budget for prefill.
            const auto merge = width <= 8 ? qsa_short_merge_kernel : qsa_sparse_merge_kernel;
            merge<<<grid, kHeadDim, 0, execution.stream>>>(partials, r, uni, split_cap, gate, out);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    // Quantized K rows hold R k: their scores take R q.
    const auto rotated_query = [&]() {
        Tensor rq = workspace.alloc(DType::BF16, {kHeadDim, kQueryHeads, width * batch});
        // The supported query head counts (16 and 24) are multiples of four.
        // One BF16 source plus the rotated destination. Above L2, DRAM
        // traffic erases the gain from the packed butterfly.
        const std::size_t working =
            std::size_t(width) * batch * kQueryHeads * kHeadDim * (2 * sizeof(__nv_bfloat16));
        // Four heads per CTA. Keep four or more CTAs per SM available.
        const auto heads_total = std::int64_t(width) * batch * kQueryHeads;
        if (width >= 32 && heads_total >= 16LL * execution.multiprocessor_count &&
            working <= class_l2_bytes(device_class())) {
            qsa_packet_query_kernel<<<dim3(kQueryHeads / 4, width, batch), 128, 0,
                                      execution.stream>>>(q, static_cast<__nv_bfloat16*>(rq.data));
        } else {
            qsa_rotate_query_kernel<<<dim3(kQueryHeads, width, batch), 32, 0, execution.stream>>>(
                q, static_cast<__nv_bfloat16*>(rq.data));
        }
        CUDA_CHECK(cudaGetLastError());
        return static_cast<const __nv_bfloat16*>(rq.data);
    };
    switch (cache.storage) {
    case KvCacheStorage::BFloat16:
        launch(q, Bf16Codec{tables, stride, static_cast<const __nv_bfloat16*>(cache.k_pages.data),
                            static_cast<const __half*>(cache.v_pages.data)});
        break;
    case KvCacheStorage::Fp8E4M3Row256:
        launch(rotated_query(),
               Fp8Codec{tables, stride, static_cast<const std::uint8_t*>(cache.k_pages.data),
                        static_cast<const std::uint8_t*>(cache.v_pages.data),
                        static_cast<const __half*>(cache.k_scale_pages.data),
                        static_cast<const __half*>(cache.v_scale_pages.data)});
        break;
#if !defined(NINFERNO_BUILD_ARCH) || NINFERNO_BUILD_ARCH < 80 // later ones: row_attention_cached
    case KvCacheStorage::Int8Group64:
        launch(rotated_query(),
               Int8Codec{tables, stride, static_cast<const std::int8_t*>(cache.k_pages.data),
                         static_cast<const std::int8_t*>(cache.v_pages.data),
                         static_cast<const __half*>(cache.k_scale_pages.data),
                         static_cast<const __half*>(cache.v_scale_pages.data)});
        break;
#endif
    default:
        throw std::invalid_argument(
            "qwen4 QSA attention: BFloat16, Fp8E4M3Row256 or Int8Group64 KV storage");
    }
}

std::size_t sparse_attention_cached_bytes(KvCacheStorage storage, std::int32_t max_keys,
                                          std::int32_t width, std::int32_t batch,
                                          std::int32_t heads, DeviceExecutionView execution) {
    if (row_attention_takes(storage))
        return row_attention_cached_bytes(width, batch, heads, execution);
    const int kQueryHeads    = heads;
    const bool invariant     = invariant_routes_active();
    const int group          = invariant ? 1 : width > kQwen4QsaMaxSparseRows ? kPrefillGroup : 0;
    const int all_groups     = batch * row_tiles(width, group);
    const int groups         = invariant ? std::min(all_groups, kInvariantRows) : all_groups;
    const std::size_t splits = split_capacity(max_keys, all_groups, execution);
    const std::size_t rows   = splits * row_tile_stride(width, group) * groups * kQueryHeads;
    const auto pad           = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    // The groups' block counts, the partials (none with one split), R q for the quantized caches.
    return pad(std::size_t(groups) * 4) +
           (splits > 1 ? pad(rows * kHeadDim * 4) + 2 * pad(rows * 4) : 0) +
           pad(std::size_t(width) * batch * kQueryHeads * kHeadDim * 2);
}

} // namespace detail::qsa

using namespace detail::qsa;

std::size_t qwen4_qsa_sparse_attention_workspace_bytes(KvCacheStorage storage,
                                                       std::int32_t max_keys, std::int32_t width,
                                                       std::int32_t batch, std::int32_t heads,
                                                       DeviceExecutionView execution) {
    return sparse_attention_cached_bytes(storage, max_keys, width, batch, heads, execution);
}

void qwen4_qsa_sparse_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Qwen4QsaRows& rows, const Qwen4QsaSelection& selection,
                                PagedKVBatchLayerView cache, WorkspaceArena& workspace, Tensor& out,
                                DeviceExecutionView execution, const Tensor* gate) {
    constexpr const char* op = "qwen4_qsa_sparse_attention";
    const int width = q.ne[2], batch = q.ne[3], kQueryHeads = q.ne[1];
    if (kQueryHeads % kKvHeads != 0 || !supported_group(kQueryHeads / kKvHeads))
        throw std::invalid_argument(std::string(op) + ": 16 or 24 query heads");
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || width <= 0 || width > kQwen4QsaMaxSparseRows || batch <= 0 ||
        cache.head_dim != kHeadDim || cache.num_kv_heads != kKvHeads)
        throw std::invalid_argument(std::string(op) + ": invalid operands");
    require_shape(q, kHeadDim, kQueryHeads, width, batch, op, "q");
    require_shape(out, kHeadDim, kQueryHeads, width, batch, op, "out");
    require_shape(k, kHeadDim, kKvHeads, width, batch, op, "k");
    require_shape(v, kHeadDim, kKvHeads, width, batch, op, "v");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(out, op, "out");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    if (gate) {
        if (gate->dtype != DType::BF16) throw std::invalid_argument(std::string(op) + ": gate");
        require_shape(*gate, kHeadDim, kQueryHeads, width, batch, op, "gate");
        require_contiguous_nonnull(*gate, op, "gate");
    }
    const auto r = rows_view(rows, width, batch, op);
    const auto s = selection_view(selection, width, batch, op);

    detail::kv_cache_append_batch_launch(k, v, rows.positions, rows.valid_columns, rows.table_rows,
                                         cache, execution.stream);

    auto scope = workspace.scope();
    detail::qsa::sparse_attention_cached(
        static_cast<const __nv_bfloat16*>(q.data), kQueryHeads, r, s.row_blocks, s.words,
        selection.max_keys, cache, workspace,
        gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr,
        static_cast<__nv_bfloat16*>(out.data), execution);
}

} // namespace ninferno::ops
