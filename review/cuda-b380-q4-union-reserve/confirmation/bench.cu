#include "shared.h"
#include "ops/qwen4_qsa/sparse_codec.cuh"
#include "ops/qwen4_qsa/rows.h"
#include "ops/common/mma.cuh"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/append/packet.cuh"

namespace ninferno::ops::detail::qsa {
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
constexpr int kUnionLimit=(2*(kTopPools+1)+kTileBlocks-1)/kTileBlocks;
__device__ __forceinline__ float* union_list(Partials p,int stride){
    static_assert(3*(kTopPools+1) <= 16*kHeadDim);
    return p.acc + kUnionLimit*stride*16*kHeadDim;
}
__global__ void __launch_bounds__(1024)
qsa_union_list(RowsView rows,UnionView u,Partials p,const std::int32_t* tables,int table_stride){
    constexpr int threads=1024;
    const int tid=threadIdx.x, live=live_rows(rows,0);
    const int words=live ? ((rows.positions[0]+live)/kPool + 32)/32:0;
    const int per=(words+threads-1)/threads;
    const int first=tid*per,last=min(words,first+per);
    const auto load=[&](int i,int w){return __ldg(u.row_blocks+i*u.words+w);};
    __shared__ int totals[threads/32];
    int own=0;
    for(int w=first;w<last;++w){
        unsigned x=0;
        for(int i=0;i<live;++i)x|=load(i,w);
        own+=__popc(x);
    }
    int total=0;
    int pos=block_exclusive_scan<threads>(own,totals,total);
    if(!tid)u.count[0]=total;
    if(!own)return;
    const auto* table=tables+std::int64_t(rows.table_rows[0])*table_stride;
    auto* out=union_list(p,rows.width);
    for(int w=first;w<last;++w){
        unsigned bits[8],x=0;
#pragma unroll
        for(int i=0;i<8;i++){bits[i]=i<live?load(i,w):0;x|=bits[i];}
        while(x){
            const int bit=__ffs(x)-1,j=w*32+bit;
            unsigned mask=0;
#pragma unroll
            for(int i=0;i<8;++i)mask|=((bits[i]>>bit)&1U)<<i;
            out[3*pos]=__int_as_float(j);
            out[3*pos+1]=__int_as_float(__ldg(table+j/kPagePools));
            out[3*pos+2]=__uint_as_float(mask);
            ++pos;
            x&=x-1;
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
    if constexpr(!Listed) for (int w = w0; w < w1; ++w) own += __popc(union_word(w));
    int count            = 0;
    const int own_offset = Listed ? 0 : block_exclusive_scan<Threads>(own, warp_totals, count);
    if constexpr(Listed) count = uni.count[z];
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
        if constexpr(Listed) {
            static_assert(Group==8 && !Pair);
            const int begin = from * kTileBlocks;
            const int limit = min(count, range.end*kTileBlocks);
            const auto* base=union_list(partials,stride);
            // Each listed split has at most four tiles (min_tiles).
            for(int i=tid;i<(range.end-from)*kTileBlocks;i+=Threads){
                const int at=begin+i;
                block_m[i]=at<limit ? __float_as_int(base[3*at]) : -1;
                page_m[i]=at<limit ? __float_as_int(base[3*at+1]) : 0;
                mask_m[i]=at<limit ? __float_as_uint(base[3*at+2]) : 0;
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


}
using namespace ninferno::ops;
using namespace ninferno::ops::detail::qsa;

__global__ void init_cache(bf* keys,__half* values,__half* scales,int n,bool fp8){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    unsigned x=i*747796405U+2891336453U;x=(x>>((x>>28)+4))^x;x*=277803737U;
    if(fp8){
        reinterpret_cast<unsigned char*>(keys)[i]=x&0xbf;
        reinterpret_cast<unsigned char*>(values)[i]=(x>>8)&0xbf;
        if(i<n/256)scales[i]=__float2half_rn(0.1f+((x>>8)&127)*.01f);
    }else{
        keys[i]=__float2bfloat16_rn((int(x&255)-128)*.01f);
        values[i]=__float2half_rn((int((x>>8)&255)-128)*.01f);
    }
}
template<int G,int D,class Codec>
void go(int w,int live,int keys,int profile,Codec codec,const vector<int>&table,int cap=256){
    int words=keys/128+1,n=w*4096,p=w*cap*16;
    vector<int>positions(w),order(keys/4);
    std::iota(positions.begin(),positions.end(),keys-w);
    std::iota(order.begin(),order.end(),0);
    vector<unsigned>mask(w*words),uni(keys/4+1);
    std::shuffle(order.begin(),order.end()-4,gen);
    for(int i=0;i<live;++i){
        int end=positions[i]+1,h=end/4;
        auto mark=[&](int j){mask[words*i+j/32]|=1U<<(j%32);uni[j]|=1U<<i;};
        if(profile==0)std::shuffle(order.begin(),order.begin()+h,gen);
        if(profile==1)std::shuffle(order.begin()+384,order.end()-4,gen);
        for(int j=0;j<512;j++)mark(order[j]);
        if(end%4)mark(h);
    }
    vector<bf>q(n),gate(n);
    auto fill=[](bf& x){x=__float2bfloat16_rn((int(gen()&255)-128)*.01f);};
    for(auto& x:q)fill(x);
    for(auto& x:gate)fill(x);
    Buf<int>P(positions),Tr(vector<int>{0}),L(vector<int>{live}),U(1),V(1);
    Buf<bf>Q(q),Gate(gate),A(n),B(n);
    Buf<unsigned>Mask(mask);
    Buf<float>acc(p*256),m(p),z(p);
    RowsView rv{P.p,nullptr,L.p,Tr.p,w,1,1};
    UnionView aa{Mask.p,U.p,words},bb{Mask.p,V.p,words};
    Partials part{acc.p,m.p,z.p};
    constexpr auto bytes=sparse_shared_bytes<Codec>();
    auto old=qsa_sparse_kernel<8,G,D,Codec>;
    auto now=qsa_sparse_kernel<8,G,D,Codec,false,true>;
    ok(cudaFuncSetAttribute(old,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    ok(cudaFuncSetAttribute(now,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    auto call=[&](cudaStream_t s,bool alt) {
        if(alt)
            qsa_union_list<<<1,1024,0,s>>>(rv,bb,part,codec.tables,codec.table_stride);
        int h=alt?(w==1?65:129):cap;
        auto fn=alt?now:old;
        auto uv=alt?bb:aa;
        fn<<<dim3(2,h,1),G*D*32,bytes,s>>>(Q.p,codec,rv,uv,cap,part,.0625f*kLog2E,Gate.p,nullptr);
        qsa_short_merge_kernel<<<dim3(16,w),256,0,s>>>(part,rv,uv,cap,Gate.p,alt?B.p:A.p);
    };
    auto left=[&](cudaStream_t s){call(s,false);};
    auto right=[&](cudaStream_t s){call(s,true);};
    left(nullptr);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
    ok(cudaMemset(acc.p,0x33,acc.n*4));ok(cudaMemset(m.p,0x33,m.n*4));ok(cudaMemset(z.p,0x33,z.n*4));
    right(nullptr);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
    string info=string(Codec::kRaw?"fp8":"bf16")+","+to_string(w)+","+to_string(keys)+","+to_string(profile)+","+to_string(live)+","+to_string(cap);
    auto a=A.get(),b=B.get();for(auto x:b)check(std::isfinite(__bfloat162float(x)),"nonfinite "+info);
    check(!memcmp(a.data(),b.data(),a.size()*2),"mismatch "+info);
    vector<int> triples;
    for(int j=0;j<int(uni.size());j++)if(uni[j]){triples.push_back(j);triples.push_back(table[j/16]);triples.push_back(uni[j]);}
    check(U.get()[0]==int(triples.size()/3)&&V.get()[0]==int(triples.size()/3),"count "+info);
    if(!triples.empty()){
        vector<int>readback(triples.size());
        ok(cudaMemcpy(readback.data(),acc.p+129*w*4096,readback.size()*4,cudaMemcpyDeviceToHost));
        check(readback==triples,"metadata "+info);
    }
    if(live==w&&cap==256)bench(left,right,info,1);
}
int main(int argc,char**argv){
    init(argc,argv);
    puts("codec,width,keys,profile,live,cap,mode,before_us,after_us,ratio,samples");
    for(bool fp8:{false,true})for(int keys:{65535,65536,131071,131072,131073,196613,262144,393216,524288}){
        int pages=(keys+63)/64,n=pages*64*512;
        vector<int>t(pages);std::iota(t.begin(),t.end(),0);std::shuffle(t.begin(),t.end(),gen);
        Buf<int>T(t);Buf<bf>K(n);Buf<__half>V(n),Scale(n/256);
        init_cache<<<n/256,256>>>(K.p,V.p,Scale.p,n,fp8);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
        auto suite=[&](auto c){
            for(int w:{1,2,3,4,5,6,7,8})for(int profile:{0,1,2}){
                if(w==1&&profile)continue;
                int live=w;
                if(w<=2)go<1,4>(w,live,keys,profile,c,t);
                else if(w<=4)go<2,2>(w,live,keys,profile,c,t);
                else go<4,2>(w,live,keys,profile,c,t);
            }
            for(int live:{0,1,2,5,7})go<4,2>(8,live,keys,0,c,t);
            for(int cap:{130,131,170})for(int w:{1,2,3,4,5,6,7,8}){
                if(w<=2)go<1,4>(w,w,keys,0,c,t,cap);
                else if(w<=4)go<2,2>(w,w,keys,0,c,t,cap);
                else go<4,2>(w,w,keys,0,c,t,cap);
            }
        };
        if(fp8)suite(Fp8Codec{T.p,pages,reinterpret_cast<unsigned char*>(K.p),reinterpret_cast<unsigned char*>(V.p),Scale.p,Scale.p});
        else suite(Bf16Codec{T.p,pages,K.p,V.p});
    }
}
