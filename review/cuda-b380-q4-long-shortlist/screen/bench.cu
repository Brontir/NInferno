#include "shared.h"


#include <cuda_runtime.h>

namespace ninferno::ops {

inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;

    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) { return x; }

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();

    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) { x = warp_reduce_sum<Warps>(x); }
    return x;
}

// Sum over a block of Threads threads (a multiple of 32); `scratch` holds one float per warp. Every
// thread returns the total; the trailing barrier lets the caller reuse `scratch` at once.
template <int Threads>
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    static_assert(Threads % kWarpSize == 0);
    constexpr int kWarps = Threads / kWarpSize;
    const int lane       = threadIdx.x & (kWarpSize - 1);
    const int warp       = threadIdx.x / kWarpSize;
    value                = warp_sum(value);
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

} // namespace ninferno::ops

using namespace ninferno::ops;
constexpr int kDim=128,kHeads=4,kPool=4,kTopPools=512,kPagePools=16,kQwen4QsaRotaryDim=64;
struct RowsView {
    const std::int32_t* positions;
    const std::int32_t* rope;
    const std::int32_t* valid; // null: every row live
    const std::int32_t* table_rows;
    int width;
    int batch;
    int axes;
    int group = 0; // rows a group of the union-sparse attention (0: min(width, 16))
    int first_group = 0; // the group a launch starts at (its grid counts from there)
};

struct SelectionView {
    float* scores;
    std::uint32_t* row_blocks;
    int pools;
    int blocks;
    int words;
    int score_rows; // rows the scores hold: rows [row0, row0 + score_rows) of every sequence
    int row0 = 0;   // the tile the index Op scores and selects (#1577)
};

__device__ __forceinline__ int live_rows(const RowsView& rows, int b) {
    return rows.valid ? max(0, min(rows.width, rows.valid[b])) : rows.width;
}

__device__ __forceinline__ int rope_position(const RowsView& rows, int i, int b, int axis) {
    return rows.rope[(axis * rows.batch + b) * rows.width + i];
}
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

// One CTA selects one row. The register capacity bounds the number of keys held by
// a thread. Larger rows use the streaming path when the capacity is exhausted.
// Ties are resolved in pool order, even when the equality bitmap needs several chunks.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
// A 4,096-pool sector owns 128 words of the still-unpublished mask.
// Fold a partial final sector into the preceding one. The filter keeps
// every score in the boundary bin, so the exact step still resolves ties.
constexpr int kSectorPools = 4096;
constexpr int kFilterBins = kSectorPools / 32;
constexpr int kListStart = 128;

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
            sel.row_blocks + (std::int64_t(b) * rows.width + row) * sel.words,
            end / kPool};
}

__global__ void qsa_sector_votes(RowsView rows, SelectionView sel) {
    const auto row = filter_row(rows, sel);
    if (row.count <= kTopPools) return;
    constexpr int warps = 8;
    __shared__ unsigned votes[warps][kFilterBins];
    const int sector = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int first = sector * kSectorPools;
    const int stop = sector + 1 == gridDim.x ? row.count : min(row.count, first + kSectorPools);
#pragma unroll
    for(int j=lane;j<kFilterBins;j+=32) votes[warp][j]=0;
    __syncwarp();
    for (int j=first+tid;j<stop;j+=warps*32)
        atomicAdd(&votes[warp][score_bin(__ldcg(row.score+j))],1U);
    __syncthreads();
    if (tid < kFilterBins) {
        unsigned sum=0;
#pragma unroll
        for(int w=0;w<warps;w++)sum+=votes[w][tid];
        row.mask[sector*kFilterBins+tid]=sum;
    }
}

__global__ void qsa_sector_boundary(RowsView rows, SelectionView sel, int sectors) {
    const auto row = filter_row(rows, sel);
    if (row.count <= kTopPools) return;
    constexpr int warps=8;
    __shared__ int totals[4], cut, size, counts[64];
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    int n = 0;
    if (tid<kFilterBins) {
        const int bucket=kFilterBins-1-tid;
        for(int g=0;g<sectors;g++) n+=row.mask[g*kFilterBins+bucket];
        int sum=__reduce_add_sync(0xffffffffU,n);
        if (!lane)totals[warp]=sum;
    }
    __syncthreads();
    if(tid<kFilterBins){
        int end=n;
#pragma unroll
        for(int d=1;d<32;d*=2){
            int x=__shfl_up_sync(0xffffffffU,end,d);
            if(lane>=d)end+=x;
        }
#pragma unroll
        for(int w=0;w<4;++w) if(w<warp)end+=totals[w];
        if(end>=kTopPools && end-n<kTopPools){
            cut=kFilterBins-1-tid;
            size=end;
        }
    }
    __syncthreads();
    if (size>kSelectThreads) {
        if(!tid)row.mask[0]=0;
        return;
    }
    for(int g=warp;g<sectors;g+=warps){
        int own=0;
#pragma unroll
        for(int i=lane;i<kFilterBins;i+=32)
            if(i>=cut)own+=row.mask[g*kFilterBins+i];
        const int sum=__reduce_add_sync(0xffffffffU,own);
        if(!lane)counts[g]=sum;
    }
    __syncthreads();
    if(!tid){
        row.mask[0]=size;
        row.mask[1]=cut;
    }
    if(tid<sectors){
        int base=0;
        for(int i=0;i<tid;++i)base+=counts[i];
        row.mask[2+tid]=base;
    }
}

__global__ void qsa_sector_gather(RowsView rows, SelectionView sel) {
    const auto row = filter_row(rows, sel);
    if (row.count <= kTopPools || !row.mask[0]) return;
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const int cut=row.mask[1], sector=blockIdx.x;
    const int first=sector*kSectorPools;
    const int stop=sector+1==gridDim.x ? row.count : min(row.count,first+kSectorPools);
    int base=row.mask[2+sector];
    __shared__ int counts[kSelectWarps];
    for(int k=first;k<stop;k+=kSelectThreads){
        const int i=k+tid;
        const bool take=i<stop && score_bin(__ldcg(row.score+i))>=cut;
        const unsigned mask=__ballot_sync(0xffffffffU,take);
        if(!lane)counts[warp]=__popc(mask);
        __syncthreads();
        const int n=counts[lane];
        const int prior=__reduce_add_sync(0xffffffffU,lane<warp?n:0);
        const int rank=prior+__popc(mask&((1U<<lane)-1));
        if(take)row.mask[kListStart+base+rank]=i;
        base+=__reduce_add_sync(0xffffffffU,n);
        __syncthreads();
    }
}

#endif

template <int kHeld, bool TieBallots = false, bool RegisterRows = (kHeld < 16), bool Filtered = false>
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
    int nv = end / kPool;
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
    bool filtered = false;
    int ordinal = tid;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (Filtered) {
        static_assert(kHeld == 1 && !RegisterRows);
        const int candidates = row_out[0];
        if (candidates) {
            filtered = true;
            nv = candidates;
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


static void test(int w,int batch,int pools,int rem,int profile,bool timed,bool padded=false){
    int words=(pools+32)/32;
    int rows=w*batch;
    int first=pools*4+rem-w;
    vector<int> pos(rows),valid(batch),order(pools);
    vector<float> scores(pools*rows);
    vector<unsigned> ref(words*rows);
    std::normal_distribution<float> gaussian(0,1);
    int shortcut=0;
    for(int b=0;b<batch;b++){
        valid[b]=!padded?w:std::max(0,w-(b%5));
        for(int i=0;i<w;i++){
            int r=b*w+i;pos[r]=(padded && b?b*2051:first)+i;
            int end=i<valid[b]?pos[r]+1:0,n=end/4;
            auto* p=&scores[pools*r];
            for(int j=0;j<pools;j++){
                if(profile==0){
                    float t=0;
                    for(int h=0;h<4;h++)t+=std::max(0.f,gaussian(gen));
                    p[j]=t;
                }
                else if(profile==1)p[j]=0.f;
                else if(profile==2)p[j]=float(j%23);
                else if(profile==3)p[j]=std::abs(gaussian(gen))*0.0001f;
                else if(profile==4)p[j]=(j*7%11)?0.5f:0.f;
                else if(profile==5)p[j]=j<1024?7.f:1.f;
                else if(profile==6)p[j]=j<1025?7.f:1.f;
                else p[j]=j%17?std::numeric_limits<float>::denorm_min():0.f;
            }
            if(profile)std::shuffle(p,p+n,gen);
            std::iota(order.begin(),order.end(),0);
            std::partial_sort(order.begin(),order.begin()+std::min(n,512),order.begin()+n,[&](int a,int b){return p[a]==p[b]?a<b:p[a]>p[b];});
            auto bit=[&](int j){ref[words*r+j/32]|=1U<<(j%32);};
            for(int j=0;j<std::min(512,n);j++)bit(order[j]);if(end%4)bit(n);
            if(n>512){
                auto bin=[&](float x){unsigned u;memcpy(&u,&x,4);return std::clamp(int(u>>19)-125*16,0,127);};
                int cut=bin(p[order[511]]);
                shortcut+=std::count_if(p,p+n,[&](float x){return bin(x)>=cut;})<=1024;
            }
        }
    }
    Buf<int>P(pos),V(valid);Buf<float>F(scores);Buf<unsigned>A(ref.size()),B(ref.size());
    RowsView rv{P.p,nullptr,padded?V.p:nullptr,nullptr,w,batch,1};
    SelectionView x{F.p,A.p,pools,pools+1,words,w},y=x;y.row_blocks=B.p;
    int sh=(kRadixBins+words)*4;
    int n=pools/kSectorPools;
    auto old=[&](cudaStream_t s){qsa_select_kernel<16><<<dim3(w,batch),1024,sh,s>>>(rv,x);};
    auto now=[&](cudaStream_t s){
        qsa_sector_votes<<<dim3(n,w,batch),256,0,s>>>(rv,y);
        qsa_sector_boundary<<<dim3(1,w,batch),256,0,s>>>(rv,y,n);
        qsa_sector_gather<<<dim3(n,w,batch),1024,0,s>>>(rv,y);
        qsa_select_kernel<1,false,false,true><<<dim3(w,batch),1024,sh,s>>>(rv,y);
    };
    if(sh>=48*1024-256) {
        const auto configure=[&](auto func) {
            cudaFuncAttributes a{};
            ok(cudaFuncGetAttributes(&a,func));
            static int logged=0;
            if(logged<2)fprintf(stderr,"dynamic=%d static=%zu limit=%d\n",sh,a.sharedSizeBytes,a.maxDynamicSharedSizeBytes);
            ++logged;
            ok(cudaFuncSetAttribute(func,cudaFuncAttributeMaxDynamicSharedMemorySize,sh));
        };
        configure(qsa_select_kernel<16>);
        configure(qsa_select_kernel<1,false,false,true>);
    }
    old(nullptr);ok(cudaGetLastError());now(nullptr);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
    string info=to_string(w)+","+to_string(batch)+","+to_string(pools)+","+to_string(rem)+","+to_string(profile)+","+to_string(shortcut);
    check(A.get()==ref,"stock "+info);
    check(B.get()==ref,"new "+info);
    if(timed)bench(old,now,info,1);
}
int main(int argc,char**argv){
    init(argc,argv);
    puts("width,batch,pools,rem,profile,shortcut,mode,before_us,after_us,ratio,samples");
    for(int pools:{65536,65537,69631,98304,131072,196613,262143}){
        for(int t=0;t<4;t++)test(2,4,pools,t,t+1,false,true);
        for(auto [w,b]:vector<std::pair<int,int>>{{1,1},{4,1},{1,4},{8,1}}){
            for(int m=0;m<4;m++)test(w,b,pools,m,0,true);
            if(b==1&&w==1)for(int p=1;p<=7;p++)test(w,b,pools,p%4,p,true);
        }
    }
}
