#include "bench.h"
namespace selectop {
template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
struct DsaSelectSplit {
    int chunks = 1; // blocks a column; one: the kernel that walks the column alone
    int keys   = 0; // the scores a chunk takes
};

inline constexpr int kDsaChunkStep       = 1024; // a key a thread
inline constexpr int kDsaMinChunkKeys    = 4 * kDsaChunkStep;
inline constexpr int kDsaSplitPasses     = 5;    // a split's launches: four digits and the set
inline constexpr int kDsaSplitMaxWaves   = 4;    // the most blocks of a split an SM is given
inline constexpr int kDsaSplitLaunchKeys = 8192; // the walk its four further launches cost

// Both forms walk a column's scores five times, so the split wins by the longest walk an SM is
// given: its blocks times their keys, a block's start and its sums over the chunks counted as the
// least chunk.
[[nodiscard]] constexpr DsaSelectSplit dsa_select_split(int max_keys, int columns, int sms) {
    DsaSelectSplit best{1, max_keys};
    if (sms < 1 || columns < 1 || max_keys < 1) return best;
    const auto walk = [&](int chunks, int keys) {
        const std::int64_t blocks = std::int64_t{columns} * chunks;
        return ((blocks - 1) / sms + 1) * (keys + kDsaMinChunkKeys);
    };
    std::int64_t shortest = walk(1, max_keys) - kDsaSplitLaunchKeys;
    for (int waves = 1; waves <= kDsaSplitMaxWaves; ++waves) {
        const int most   = (max_keys - 1) / kDsaMinChunkKeys + 1;
        const int chunks = std::min(waves * sms / columns, most);
        if (chunks < 2) continue;
        const int keys = ((max_keys - 1) / (chunks * kDsaChunkStep) + 1) * kDsaChunkStep;
        if (walk(chunks, keys) < shortest) {
            best     = {(max_keys - 1) / keys + 1, keys};
            shortest = walk(chunks, keys);
        }
    }
    return best;
}

// The kernels of a dsa_select call whose scores fit one tile: the scores, then the selection.
[[nodiscard]] constexpr int dsa_select_launches(int max_keys, int columns, int sms) {
    return 1 + (dsa_select_split(max_keys, columns, sms).chunks > 1 ? kDsaSplitPasses : 1);
}

constexpr int kSelectThreads = kDsaChunkStep;
namespace baseline {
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
        const int i    = tid + tile * kSelectThreads;
        resident[tile] = i < n ? order_key(row_scores[i]) : 0U;
    }
    // Radix select: the key of the top_k-th largest score, and how many keys equal to it to take.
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
                if (tid + tile * kSelectThreads < n && (k & mask) == prefix)
                    atomicAdd(&hist[(k >> shift) & 255U], 1);
            }
        }
        __syncthreads();
        if (tid < 32) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        mask |= 255U << shift;
        __syncthreads();
    }
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    const auto emit = [&](int s, std::uint32_t k) {
        emit_tile(s, s < n, k, threshold, ties, out, warp_sums, &written, &ties_seen);
    };
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int base = tile * kSelectThreads;
            if (base >= n) break;
            emit(base + tid, resident[tile]);
        }
    }
    for (int i = written + tid; i < top_k; i += kSelectThreads) out[i] = -1;
    if (tid == 0) counts[t] = written;
}

template <bool Cache>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Cache) {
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


}
namespace u21 {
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
        const int i    = tid + tile * kSelectThreads;
        resident[tile] = i < n ? order_key(row_scores[i]) : 0U;
    }
    // Radix select: the key of the top_k-th largest score, and how many keys equal to it to take.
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
                if (tid + tile * kSelectThreads < n && (k & mask) == prefix)
                    atomicAdd(&hist[(k >> shift) & 255U], 1);
            }
        }
        __syncthreads();
        if (tid < 32) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        mask |= 255U << shift;
        __syncthreads();
    }
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    const auto emit = [&](int s, std::uint32_t k) {
        emit_tile(s, s < n, k, threshold, ties, out, warp_sums, &written, &ties_seen);
    };
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int base = tile * kSelectThreads;
            if (base >= n) break;
            emit(base + tid, resident[tile]);
        }
    }
    for (int i = written + tid; i < top_k; i += kSelectThreads) out[i] = -1;
    if (tid == 0) counts[t] = written;
}

template <bool Cache>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Cache) {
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

template <int Block>
__global__ __launch_bounds__(Block) void select_split_kernel(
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
    constexpr bool last = Block == kSelectThreads;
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
        for (int i = warp; i < chunks; i += Block / 32) {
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
        for (int s = base + tid; s < end; s += Block) {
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


}
namespace u22 {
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
        const int i    = tid + tile * kSelectThreads;
        resident[tile] = i < n ? order_key(row_scores[i]) : 0U;
    }
    // Radix select: the key of the top_k-th largest score, and how many keys equal to it to take.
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
                if (tid + tile * kSelectThreads < n && (k & mask) == prefix)
                    atomicAdd(&hist[(k >> shift) & 255U], 1);
            }
        }
        __syncthreads();
        if (tid < 32) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        mask |= 255U << shift;
        __syncthreads();
    }
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    const auto emit = [&](int s, std::uint32_t k) {
        emit_tile(s, s < n, k, threshold, ties, out, warp_sums, &written, &ties_seen);
    };
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int base = tile * kSelectThreads;
            if (base >= n) break;
            emit(base + tid, resident[tile]);
        }
    }
    for (int i = written + tid; i < top_k; i += kSelectThreads) out[i] = -1;
    if (tid == 0) counts[t] = written;
}

template <bool Cache>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Cache) {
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

template <int Block>
__global__ __launch_bounds__(Block) void select_split_kernel(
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
    constexpr bool last = Block == kSelectThreads;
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
        for (int i = warp; i < chunks; i += Block / 32) {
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
        for (int s = base + tid; s < end; s += Block) {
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


}
namespace u23 {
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
    // Radix select: the key of the top_k-th largest score, and how many keys equal to it to take.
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
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
        // One consecutive run per warp. Each 16-bit field counts at
        // most 8192 keys including equal scores on the last stripe.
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

template <bool Cache>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Cache) {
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


}
namespace u24 {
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

// One column a block: the exact top_k of its scores by an 8-bit radix select over the order keys
// (most significant byte first), then the set in increasing key position.
template <int Tiles>
__device__ __forceinline__ void select_row(const std::int32_t* positions, int column0, int top_k,
                                           const float* scores, int stride, std::int32_t* indices,
                                           std::int32_t* counts) {
    __shared__ int hist[8 * 257];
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
        const int i    = tid + tile * kSelectThreads;
        resident[tile] = i < n ? order_key(row_scores[i]) : 0U;
    }
    // Radix select: the key of the top_k-th largest score, and how many keys equal to it to take.
    if (tid == 0) {
        s_prefix = 0;
        s_need   = top_k;
    }
    std::uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        const bool replicate = Tiles == 0 && shift == 24;
        for (int i = tid; i < (replicate ? 8 * 257 : 256); i += kSelectThreads) hist[i] = 0;
        int* bins = hist + (replicate ? 257 * (tid >> 7) : 0);
        __syncthreads();
        const std::uint32_t prefix = s_prefix;
        if constexpr (Tiles == 0) {
            for (int s = tid; s < n; s += kSelectThreads) {
                const std::uint32_t k = order_key(row_scores[s]);
                if ((k & mask) == prefix) atomicAdd(&bins[(k >> shift) & 255U], 1);
            }
        } else {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const std::uint32_t k = resident[tile];
                if (tid + tile * kSelectThreads < n && (k & mask) == prefix)
                    atomicAdd(&bins[(k >> shift) & 255U], 1);
            }
        }
        __syncthreads();
        if (replicate) {
            if (tid < 256) {
                int sum = hist[tid];
#pragma unroll
                for (int j = 1; j < 8; ++j) sum += hist[257 * j + tid];
                hist[tid] = sum;
            }
            __syncthreads();
        }
        if (tid < 32) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        mask |= 255U << shift;
        __syncthreads();
    }
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    const auto emit = [&](int s, std::uint32_t k) {
        emit_tile(s, s < n, k, threshold, ties, out, warp_sums, &written, &ties_seen);
    };
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int base = tile * kSelectThreads;
            if (base >= n) break;
            emit(base + tid, resident[tile]);
        }
    }
    for (int i = written + tid; i < top_k; i += kSelectThreads) out[i] = -1;
    if (tid == 0) counts[t] = written;
}

template <bool Cache>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Cache) {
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


}
namespace u25 {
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

// One column a block: the exact top_k of its scores by an 8-bit radix select over the order keys
// (most significant byte first), then the set in increasing key position.
template <int Tiles>
__device__ __forceinline__ void select_row(const std::int32_t* positions, int column0, int top_k,
                                           const float* scores, int stride, std::int32_t* indices,
                                           std::int32_t* counts) {
    __shared__ int hist[8 * 257];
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
        const int i    = tid + tile * kSelectThreads;
        resident[tile] = i < n ? order_key(row_scores[i]) : 0U;
    }
    // Radix select: the key of the top_k-th largest score, and how many keys equal to it to take.
    if (tid == 0) {
        s_prefix = 0;
        s_need   = top_k;
    }
    std::uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        const bool replicate = shift == 24;
        for (int i = tid; i < (replicate ? 8 * 257 : 256); i += kSelectThreads) hist[i] = 0;
        int* bins = hist + (replicate ? 257 * (tid & 7) : 0);
        __syncthreads();
        const std::uint32_t prefix = s_prefix;
        if constexpr (Tiles == 0) {
            for (int s = tid; s < n; s += kSelectThreads) {
                const std::uint32_t k = order_key(row_scores[s]);
                if ((k & mask) == prefix) atomicAdd(&bins[(k >> shift) & 255U], 1);
            }
        } else {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const std::uint32_t k = resident[tile];
                if (tid + tile * kSelectThreads < n && (k & mask) == prefix)
                    atomicAdd(&bins[(k >> shift) & 255U], 1);
            }
        }
        __syncthreads();
        if (replicate) {
            if (tid < 256) {
                int sum = hist[tid];
#pragma unroll
                for (int j = 1; j < 8; ++j) sum += hist[257 * j + tid];
                hist[tid] = sum;
            }
            __syncthreads();
        }
        if (tid < 32) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        mask |= 255U << shift;
        __syncthreads();
    }
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    const auto emit = [&](int s, std::uint32_t k) {
        emit_tile(s, s < n, k, threshold, ties, out, warp_sums, &written, &ties_seen);
    };
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int base = tile * kSelectThreads;
            if (base >= n) break;
            emit(base + tid, resident[tile]);
        }
    }
    for (int i = written + tid; i < top_k; i += kSelectThreads) out[i] = -1;
    if (tid == 0) counts[t] = written;
}

template <bool Cache>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Cache) {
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


}
void run(){
    for(int W:{2050,3079,4096,4221,6263,7077,8192,9000,12001,16384,32991,65536,130811})
    for(int T:{1,4,16,96})for(int kind:{0,1,2,3}){
        if(kind>1&&(T!=4 || (W!=4096&&W!=8192&&W!=32991)))continue;
        constexpr int K=2048;
        auto split=dsa_select_split(W,T,sms);
        bool single=split.chunks==1;
        if(W>70000&&T>16)continue;
        Buf<int> pos(T+1),indices((T+1)*K),counts(T+1);
        Buf<float> scores(size_t(W)*T);
        Buf<baseline::SplitChunk> tab(size_t(T)*split.chunks);
        auto p=blank<int>(T+1), ci=blank<int>(indices.n),co=blank<int>(T+1);
        auto x=blank<float>(scores.n);
        for(int t=0;t<T;t++){
            int n=(kind==3&&t==1)?K-7:W-t;p[t+1]=n-1;
            float* row=x.data()+size_t(t)*W;
            std::vector<int> idx(n);
            for(int i=0;i<n;++i){
                idx[i]=i;
                float z=0.f;
                for(int j=0;j<4;++j){
                    float a=float(int(rng()%65535)-32767)/32768.f;
                    z+=std::max(a,0.f)*(j&1?-0.681f:0.73f);
                }
                row[i]=kind==0?z:kind==1?float(int(z*10)):kind==2?7.f:i&1?-0.f:+0.f;
            }
            auto cmp=[&](int a,int b){
                if(row[a]!=row[b])return row[a]>row[b];
                if(std::signbit(row[a])!=std::signbit(row[b]))return !std::signbit(row[a]);
                return a<b;
            };
            if(n>K){std::nth_element(idx.begin(),idx.begin()+K,idx.end(),cmp);idx.resize(K);}
            std::sort(idx.begin(),idx.end());
            idx.resize(K,-1);
            std::copy(idx.begin(),idx.end(),ci.begin()+(t+1)*K);
            co[t+1]=std::min(n,K);
        }
        pos.up(p);scores.up(x);
#define DEV_SEL_baseline baseline::select_split_kernel<<<dim3(split.chunks,T),1024,0,s>>>(pos.p,1,K,scores.p,W,reinterpret_cast<baseline::SplitChunk*>(tab.p),split.keys,pass,indices.p,counts.p);
#define DEV_SEL_u21 auto fn=pass==4?u21::select_split_kernel<1024>:u21::select_split_kernel<256>; fn<<<dim3(split.chunks,T),pass==4?1024:256,0,s>>>(pos.p,1,K,scores.p,W,reinterpret_cast<u21::SplitChunk*>(tab.p),split.keys,pass,indices.p,counts.p)
#define DEV_SEL_u22 auto fn=pass==4?u22::select_split_kernel<1024>:u22::select_split_kernel<512>; fn<<<dim3(split.chunks,T),pass==4?1024:512,0,s>>>(pos.p,1,K,scores.p,W,reinterpret_cast<u22::SplitChunk*>(tab.p),split.keys,pass,indices.p,counts.p)
#define DEV_SEL_u23 exit(6)
#define DEV_SEL_u24 exit(6)
#define DEV_SEL_u25 exit(6)
#define RUN_SEL(NS) do{ \
    if(single&&W>8192)NS::select_kernel<false><<<T,1024,0,s>>>(pos.p,1,K,scores.p,W,indices.p,counts.p); else if(single)NS::select_kernel<true><<<T,1024,0,s>>>(pos.p,1,K,scores.p,W,indices.p,counts.p); \
    else for(int pass=0;pass<kDsaSplitPasses;pass++){ \
       \
      DEV_SEL_##NS; \
    } \
}while(0)
        for(int variant:{21,22,23,24,25}){
            if((variant<23)==single||(variant==23&&W>8192)||(variant==24&&W<=8192))continue;
            auto launch=[&](bool cand){
                if(!cand) RUN_SEL(baseline);
                else if(variant==21) RUN_SEL(u21);
                else if(variant==22) RUN_SEL(u22);
                else if(variant==23) RUN_SEL(u23);
                else if(variant==24) RUN_SEL(u24);
                else RUN_SEL(u25);
            };
            check(launch,[&](bool){compare(ci,indices.get());compare(co,counts.get());tab.get();indices.reset();counts.reset();tab.reset();});
            auto tag="u"+std::to_string(variant);
            bench(tag.c_str(),
                  W,T,split.chunks,K,kind,single?24:8,launch);
        }
#undef RUN_SEL
    }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");selectop::run();CK(cudaStreamDestroy(s));return 0;}
