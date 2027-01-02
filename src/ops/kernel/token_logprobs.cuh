#pragma once

// Implements: ops::token_logprobs (include/ninferno/ops/sampling.h)
// Match: contiguous BF16 logits [physical_rows,B], token domain <= 2^20.
// One block per row. The online log-sum-exp also keeps the best three keys
// per stripe. Try a short certified list, then the original radix path.
// Otherwise narrow the threshold by two more digits and gather the top.
// The ordered BF16 bits and inverted id together give each key a unique rank.

#include "ninferno/ops/sampling.h"

#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace ninferno::ops {

inline constexpr int kLogprobBlock   = 1024;
inline constexpr int kLogprobIdBits  = 20;
inline constexpr int kLogprobBins    = 4096; // the widest digit, 12 bits
inline constexpr int kLogprobDigits  = 3;
inline constexpr int kLogprobShortlist = 128;
static_assert(2 * kLogprobShortlist <= kLogprobBins);
static_assert(kLogprobShortlist <= kLogprobBlock);
// Digits of the 36-bit key, most significant first: bits [24,36), [12,24), [0,12).
__host__ __device__ constexpr int logprob_shift(int digit) { return (2 - digit) * 12; }
__host__ __device__ constexpr int logprob_width(int /*digit*/) { return 12; }

static_assert(kMaximumLogprobTokenDomain == (1 << kLogprobIdBits));
static_assert(kLogprobBins % kLogprobBlock == 0);

// NaN reads as -inf; +inf as the largest finite float, so a row holding it keeps a finite
// log-sum-exp (inf - inf would make every value NaN).
__device__ __forceinline__ float logprob_value(__nv_bfloat16 raw) {
    const float value = __bfloat162float(raw);
    return isnan(value) ? -CUDART_INF_F : fminf(value, 3.402823466e+38F);
}

// Higher logit => higher key; equal logits => the lower id has the higher key. NaN is -inf and
// -0 is +0.
__device__ __forceinline__ unsigned long long logprob_key(__nv_bfloat16 raw, int id) {
    unsigned int bits = __bfloat16_as_ushort(raw);
    if ((bits & 0x7fffu) > 0x7f80u) { bits = 0xff80u; }
    if ((bits & 0x7fffu) == 0u) { bits = 0u; }
    const unsigned int ordered = (bits & 0x8000u) ? ((~bits) & 0xffffu) : (bits ^ 0x8000u);
    return (static_cast<unsigned long long>(ordered) << kLogprobIdBits) |
           static_cast<unsigned long long>((1u << kLogprobIdBits) - 1u - static_cast<unsigned>(id));
}

__device__ __forceinline__ int logprob_key_id(unsigned long long key) {
    return static_cast<int>((1u << kLogprobIdBits) - 1u -
                            static_cast<unsigned>(key & ((1u << kLogprobIdBits) - 1u)));
}

// Merges two (max, sum of exp(x - max)) pairs.
__device__ __forceinline__ void logprob_merge(float& m, float& s, float other_m, float other_s) {
    const float top = fmaxf(m, other_m);
    if (top == -CUDART_INF_F) { return; }
    s = s * expf(m - top) + other_s * expf(other_m - top);
    m = top;
}

// Adds one to hist[bin] for every lane whose bin is >= 0, one atomic per distinct bin in the warp
// (logits cluster in few bins). Every lane of the warp must call.
__device__ __forceinline__ void logprob_count(int* hist, int bin) {
    const unsigned int peers = __match_any_sync(0xffffffffu, bin);
    if (bin >= 0 && static_cast<int>(threadIdx.x & 31u) == __ffs(static_cast<int>(peers)) - 1) {
        atomicAdd(&hist[bin], __popc(peers));
    }
}

// Keep independent BF16 loads in flight before consuming them. The callback sees the
// original per-thread order, including uniform participation at the tail for warp matches.
template <class Consume>
__device__ __forceinline__ void logprob_stripes(const __nv_bfloat16* x, int begin, int end,
                                                Consume consume) {
    constexpr int kBatch = 4;
    int base             = begin;
    for (; base + kBatch * kLogprobBlock <= end; base += kBatch * kLogprobBlock) {
        const int start = base + static_cast<int>(threadIdx.x);
        __nv_bfloat16 values[kBatch];
#pragma unroll
        for (int i = 0; i < kBatch; ++i) { values[i] = x[start + i * kLogprobBlock]; }
#pragma unroll
        for (int i = 0; i < kBatch; ++i) { consume(values[i], start + i * kLogprobBlock, true); }
    }
    for (; base < end; base += kLogprobBlock) {
        const int v = base + static_cast<int>(threadIdx.x);
        consume(v < end ? x[v] : __float2bfloat16(0.0f), v, v < end);
    }
}

// Each thread visits ids in increasing order. Keep the first maximum
// even when all live values map to minus infinity. Inactive stripes have
// first_id >= token_domain and cannot lower the initial bound.
__device__ __forceinline__ void logprob_lane(const __nv_bfloat16* x, int token_domain, int first,
                                             float& m, float& s, int& first_id) {
    first_id = first;
    m        = -CUDART_INF_F;
    s        = 0.0f;
    // The running maximum does not depend on the sum. Issue independent
    // loads, then form all eight prefix maxima before the ordered additions.
    constexpr int width = 8;
    const auto add      = [&](float value, float before, int id) {
        if (value == -CUDART_INF_F) return;
        const float weight = expf(-fabsf(value - before));
        const bool rises   = value > before;
        s                  = rises ? s * weight + 1.0F : s + weight;
        first_id           = rises ? id : first_id;
    };
    int id = first;
    for (; id + (width - 1) * kLogprobBlock < token_domain; id += width * kLogprobBlock) {
        float values[width], previous[width];
#pragma unroll
        for (int j = 0; j < width; ++j) {
            values[j]   = logprob_value(x[id + j * kLogprobBlock]);
            previous[j] = m;
            m           = fmaxf(m, values[j]);
        }
#pragma unroll
        for (int j = 0; j < width; ++j) { add(values[j], previous[j], id + j * kLogprobBlock); }
    }
    for (; id < token_domain; id += kLogprobBlock) {
        const float value = logprob_value(x[id]);
        add(value, m, id);
        m = fmaxf(m, value);
    }
}

__device__ __noinline__ void logprob_single(const __nv_bfloat16* x, int token_domain,
                                            const int* sampled, TokenLogprobs* out, int row,
                                            float* warp_m, float* warp_s, int& best,
                                            bool identify) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float m, s;
    int first_id;
    if (threadIdx.x == 0) best = token_domain;
    logprob_lane(x, token_domain, threadIdx.x, m, s, first_id);
    const float local_max = m;
    for (int offset = 16; offset > 0; offset >>= 1) {
        logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, offset),
                      __shfl_down_sync(0xffffffffu, s, offset));
    }
    if (lane == 0) {
        warp_m[warp] = m;
        warp_s[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        m = warp_m[lane];
        s = warp_s[lane];
        for (int offset = 16; offset > 0; offset >>= 1) {
            logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, offset),
                          __shfl_down_sync(0xffffffffu, s, offset));
        }
        if (lane == 0) {
            const float total = m + logf(s);
            const int token   = sampled[row];
            out[row].sampled  = token >= 0 && token < token_domain ? logprob_value(x[token]) - total
                                                                   : -CUDART_INF_F;
            warp_m[0]         = total;
            warp_s[0]         = m;
        }
    }
    __syncthreads();
    if (!identify) {
        if (threadIdx.x == 0) out[row].count = 0;
        return;
    }
    if (local_max == warp_s[0]) atomicMin(&best, first_id);
    __syncthreads();
    if (threadIdx.x == 0) {
        out[row].count     = 1;
        out[row].ids[0]    = best;
        out[row].values[0] = logprob_value(x[best]) - warp_m[0];
    }
}

// The original first cross-warp offsets are 16 and 8. Therefore warp
// indices with the same low three bits can finish both in one block.
inline constexpr int kLogprobGroups = 8;
static_assert(kLogprobBlock == 32 * 32 && kMaximumTopLogprobs > 2 * kLogprobGroups);

__global__ void logprob_groups(const __nv_bfloat16* logits, int pitch, int domain,
                               TokenLogprobs* out) {
    __shared__ float maxima[4], sums[4];
    __shared__ int best;
    const int row = blockIdx.y, group = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first = (group + warp * kLogprobGroups) * 32 + lane;
    const auto* x   = logits + static_cast<std::int64_t>(row) * pitch;
    if (threadIdx.x == 0) best = domain;
    int first_id;
    float m, s;
    logprob_lane(x, domain, first, m, s, first_id);
    const float local = m;
    for (int offset = 16; offset; offset >>= 1) {
        logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, offset),
                      __shfl_down_sync(0xffffffffu, s, offset));
    }
    if (lane == 0) {
        maxima[warp] = m;
        sums[warp]   = s;
    }
    __syncthreads();
    if (warp == 0) {
        m = maxima[lane % 4];
        s = sums[lane % 4];
        for (int offset = 2; offset; offset >>= 1) {
            logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, offset),
                          __shfl_down_sync(0xffffffffu, s, offset));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        maxima[0] = m;
        // Only slots below count are output. Slot zero is reserved.
        out[row].values[1 + 2 * group] = m;
        out[row].values[2 + 2 * group] = s;
    }
    __syncthreads();
    if (local == maxima[0]) atomicMin(&best, first_id);
    __syncthreads();
    if (threadIdx.x == 0) out[row].ids[1 + group] = best;
}

__global__ void logprob_join(const __nv_bfloat16* logits, int pitch, int domain, const int* sampled,
                             bool identify, TokenLogprobs* out) {
    const int row = blockIdx.x, lane = threadIdx.x;
    auto& result = out[row];
    float m = -CUDART_INF_F, s = 0.0F;
    int best = domain;
    if (lane < kLogprobGroups) {
        m                           = result.values[1 + 2 * lane];
        s                           = result.values[2 + 2 * lane];
        best                        = result.ids[1 + lane];
        result.values[1 + 2 * lane] = result.values[2 + 2 * lane] = 0.0f;
        result.ids[1 + lane]                                      = 0;
    }
    for (int offset = kLogprobGroups / 2; offset; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, m, offset);
        const int id      = __shfl_down_sync(0xffffffffu, best, offset);
        if (other > m || (other == m && id < best)) best = id;
        logprob_merge(m, s, other, __shfl_down_sync(0xffffffffu, s, offset));
    }
    if (lane != 0) return;
    const auto* x     = logits + static_cast<std::int64_t>(row) * pitch;
    const float total = m + logf(s);
    const int token   = sampled[row];
    result.sampled = token >= 0 && token < domain ? logprob_value(x[token]) - total : -CUDART_INF_F;
    result.count   = identify ? 1 : 0;
    if (identify) {
        result.ids[0]    = best;
        result.values[0] = logprob_value(x[best]) - total;
    }
}

// Each thread owns every 1024th id. The low ten bits need no storage while
// a key stays in that thread. Restore them before comparing different lanes.
__device__ __forceinline__ unsigned long long logprob_restore(unsigned part) {
    if (part == 0) return 0;
    return (static_cast<unsigned long long>(part) << 10) | (1023u - threadIdx.x);
}

__device__ __forceinline__ void logprob_raise(unsigned long long* high, unsigned long long key) {
    for (int delta = 16; delta; delta /= 2) {
        key = max(key, __shfl_down_sync(0xffffffffu, key, delta));
    }
    if ((threadIdx.x & 31u) == 0) atomicMax(high, key);
}

template <class Request>
__launch_bounds__(kLogprobBlock) __global__
    void token_logprobs_kernel(const __nv_bfloat16* logits, std::int32_t physical_rows,
                               std::int32_t token_domain, const std::int32_t* sampled,
                               const SamplingConfig* configs, Request request, TokenLogprobs* out) {
    int row    = static_cast<int>(blockIdx.x);
    int column = row;
    int want;
    if constexpr (std::is_same_v<Request, TokenLogprobWindow>) {
        const auto entry = request.requests[blockIdx.y];
        if (row >= entry.produced) return;
        const int base = static_cast<int>(blockIdx.y * gridDim.x);
        column         = base + (row == entry.produced - 1 ? entry.last_column : row);
        row += base;
        want = entry.alternatives;
    } else {
        want = configs != nullptr ? configs[row].logprobs : request;
    }
    if (want < 0) return;
    const int top                = min(min(want, kMaximumTopLogprobs), token_domain);
    const auto* x                = logits + static_cast<std::int64_t>(column) * physical_rows;
    const int lane             = static_cast<int>(threadIdx.x & 31u);
    const int warp             = static_cast<int>(threadIdx.x >> 5);
    constexpr int kBinsPerThread = kLogprobBins / kLogprobBlock;

    using Scan = cub::BlockScan<int, kLogprobBlock>;
    __shared__ typename Scan::TempStorage scan_storage;
    __shared__ int hist[kLogprobBins];
    __shared__ float warp_m[kLogprobBlock / 32];
    __shared__ float warp_s[kLogprobBlock / 32];
    __shared__ unsigned long long prefix;
    __shared__ int remaining;
    __shared__ int coarse_count;
    __shared__ int picked_count;
    __shared__ unsigned long long picked[kMaximumTopLogprobs];

    if (top <= 1) {
        logprob_single(x, token_domain, sampled, out, row, warp_m, warp_s, picked_count, top == 1);
        return;
    }
    __shared__ unsigned long long winners[32], floor_key, third;
    if (threadIdx.x == 0) {
        floor_key = third = 0;
        picked_count      = 0;
    }
    static_assert(kLogprobBlock == (1 << 10));
    unsigned leaders[3] = {};
    // Pass 1: the online log-sum-exp and each stripe's first three keys.
    float m = -CUDART_INF_F;
    float s = 0.0f;
    static_assert(kLogprobBlock == 1024 && kLogprobIdBits == 20);
    const auto rank_one = [&](__nv_bfloat16 raw, int id) {
        // The stripe already fixes the low ten id bits.
        auto bits              = static_cast<unsigned>(__bfloat16_as_ushort(raw));
        const auto magnitude   = bits & 0x7fffu;
        bits                   = magnitude > 0x7f80u ? 0xff80u : magnitude ? bits : 0u;
        const unsigned ordered = bits ^ ((0u - (bits >> 15)) & 0x7fffu) ^ 0x8000u;
        unsigned packed        = (ordered << 10) | (1023u - static_cast<unsigned>(id >> 10));
#pragma unroll
        for (auto& kept : leaders) {
            const auto next = min(packed, kept);
            kept            = max(packed, kept);
            packed          = next;
        }
        return fminf(__uint_as_float(bits << 16), 3.402823466e+38F);
    };
    constexpr int width = 12;
    // The rank state and the previous maximum do not depend on the sum.
    // Issue the independent loads first, keeping the FP32 additions ordered.
    const auto add = [&](float value, float before) {
        const float contribution = value == -CUDART_INF_F ? 0.0F : expf(-fabsf(value - before));
        s                        = value > before ? s * contribution + 1.0F : s + contribution;
    };
    int id = threadIdx.x;
    for (; id + (width - 1) * kLogprobBlock < token_domain; id += width * kLogprobBlock) {
        float values[width], previous[width];
#pragma unroll
        for (int p = 0; p < width; p++) {
            const int v    = id + p * kLogprobBlock;
            const auto raw = x[v];
            values[p]      = rank_one(raw, v);
            previous[p]    = m;
            m              = fmaxf(m, values[p]);
        }
#pragma unroll
        for (int p = 0; p < width; p++) add(values[p], previous[p]);
    }
    for (; id < token_domain; id += kLogprobBlock) {
        const auto raw    = x[id];
        const float value = rank_one(raw, id);
        add(value, m);
        m = fmaxf(m, value);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, offset),
                      __shfl_down_sync(0xffffffffu, s, offset));
    }
    if (lane == 0) {
        warp_m[warp] = m;
        warp_s[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        m = warp_m[lane];
        s = warp_s[lane];
        for (int offset = 16; offset > 0; offset >>= 1) {
            logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, offset),
                          __shfl_down_sync(0xffffffffu, s, offset));
        }
        if (lane == 0) {
            const float total = m + logf(s);
            const int token   = sampled[row];
            out[row].sampled  = token >= 0 && token < token_domain ? logprob_value(x[token]) - total
                                                                   : -CUDART_INF_F;
            warp_m[0]         = total;
        }
    }
    __syncthreads();
    const float lse = warp_m[0];

    // The top-th of the warp champions cannot exceed the true top-th
    // key. A rank within any one warp is a valid lower bound as well,
    // useful when equal logits keep all winners near one another.
    const auto first  = logprob_restore(leaders[0]);
    const auto second = logprob_restore(leaders[1]);
    logprob_raise(&third, logprob_restore(leaders[2]));
    const auto rank = [&](auto key) {
        int ahead = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) ahead += __shfl_sync(0xffffffffu, key, j) > key;
        return ahead;
    };
    // Bits 5..9 of an id are identical inside its warp. Elide
    // them locally, and restore all 36 bits between warps.
    const auto local     = (leaders[0] << 5) | (31u - static_cast<unsigned>(lane));
    const int local_rank = rank(local);
    if (local_rank == 0 && first != 0) winners[warp] = first;
    if (local_rank == top - 1 && first != 0) atomicMax(&floor_key, first);
    __syncthreads();
    if (warp == 0) {
        const auto key = lane * 32 < token_domain ? winners[lane] : 0ull;
        if (rank(key) == top - 1 && key != 0) atomicMax(&floor_key, key);
    }
    __syncthreads();
    // A strict upper bound on anything omitted from the first two
    // per thread comes from the strongest third-place key.
    const auto cut         = max(floor_key, third + 1);
    const bool have_first  = first >= cut;
    const bool have_second = second >= cut;
    const int count_first  = __syncthreads_count(have_first);
    const int certified    = count_first + __syncthreads_count(have_second);
    if (certified >= top && certified <= kLogprobShortlist) {
        const auto append = [&](unsigned long long key) {
            const int pos                 = atomicAdd(&picked_count, 1);
            hist[pos]                     = static_cast<int>(key);
            hist[pos + kLogprobShortlist] = static_cast<int>(key >> 32);
        };
        if (have_first) append(first);
        if (have_second) append(second);
        __syncthreads();
        if (threadIdx.x == 0) out[row].count = top;
        if (threadIdx.x >= certified) return;
        const auto read = [&](int pos) {
            return (static_cast<unsigned long long>(hist[pos + kLogprobShortlist]) << 32) |
                   static_cast<unsigned>(hist[pos]);
        };
        const auto key = read(threadIdx.x);
        int rank       = 0;
        for (int i = 0; i < certified; ++i) rank += read(i) > key;
        if (rank < top) {
            const int id          = logprob_key_id(key);
            out[row].ids[rank]    = id;
            out[row].values[rank] = logprob_value(x[id]) - lse;
        }
        return;
    }
    // Too many or too few certified keys. Use the complete radix path.
    for (int i = static_cast<int>(threadIdx.x); i < kLogprobBins; i += kLogprobBlock) hist[i] = 0;
    if (threadIdx.x == 0) {
        prefix    = 0ull;
        remaining = top;
    }
    __syncthreads();
    logprob_stripes(x, 0, token_domain, [&](__nv_bfloat16 raw, int v, bool live) {
        const int bin   = live ? static_cast<int>(logprob_key(raw, v) >> logprob_shift(0)) : -1;
        const bool same = __all_sync(0xffffffffu, __shfl_sync(0xffffffffu, bin, 0) == bin);
        if (bin >= 0 && (!same || lane == 0)) atomicAdd(&hist[bin], same ? 32 : 1);
    });
    __syncthreads();

    // Each digit: find the bin where the count from the top reaches `remaining`, fix it in the
    // prefix, and keep what is still to take inside it.
    unsigned long long prefix_mask = 0ull;
#pragma unroll
    for (int digit = 0; digit < kLogprobDigits; ++digit) {
        const int shift = logprob_shift(digit);
        const int bins  = 1 << logprob_width(digit);
        if (digit == 1 && coarse_count <= kLogprobShortlist) {
            // coarse_count includes the threshold bucket and every higher
            // bucket. The histogram is dead. Store the low and high halves
            // separately so adjacent readers stay in adjacent banks.
            logprob_stripes(x, 0, token_domain, [&](__nv_bfloat16 raw, int v, bool live) {
                const auto key = logprob_key(raw, v);
                if (live && key >= prefix) {
                    const int pos                 = atomicAdd(&picked_count, 1);
                    hist[pos]                     = static_cast<int>(key);
                    hist[pos + kLogprobShortlist] = static_cast<int>(key >> 32);
                }
            });
            __syncthreads();
            if (threadIdx.x == 0) out[row].count = top;
            if (threadIdx.x >= coarse_count) return;
            const auto read_key = [&](int i) {
                return (static_cast<unsigned long long>(hist[i + kLogprobShortlist]) << 32) |
                       static_cast<unsigned>(hist[i]);
            };
            const auto key = read_key(threadIdx.x);
            const int id   = logprob_key_id(key);
            int rank       = 0;
            for (int i = 0; i < coarse_count; ++i) { rank += read_key(i) > key; }
            if (rank < top) {
                out[row].ids[rank]    = id;
                out[row].values[rank] = logprob_value(x[id]) - lse;
            }
            return;
        }
        if (digit > 0) {
            __syncthreads();
            for (int i = static_cast<int>(threadIdx.x); i < kLogprobBins; i += kLogprobBlock) {
                hist[i] = 0;
            }
            __syncthreads();
            const unsigned long long want_prefix = prefix;
            // The final digit holds only the low id bits. The prefix already fixes
            // the rest, so all its matches are inside one aligned id interval.
            static_assert(logprob_width(2) <= kLogprobIdBits && logprob_shift(2) == 0);
            const int begin = digit == 2 ? logprob_key_id(want_prefix | (bins - 1)) : 0;
            const int end   = digit == 2 ? min(begin + bins, token_domain) : token_domain;
            logprob_stripes(x, begin, end, [&](__nv_bfloat16 raw, int v, bool live) {
                int bin = -1;
                if (live) {
                    const unsigned long long key = logprob_key(raw, v);
                    if ((key & prefix_mask) == want_prefix)
                        bin = static_cast<int>(key >> shift) & (bins - 1);
                }
                logprob_count(hist, bin);
            });
            __syncthreads();
        }
        // Thread t owns kBinsPerThread consecutive bins counted from the top bin down.
        int counts[kBinsPerThread];
        int owned = 0;
#pragma unroll
        for (int j = 0; j < kBinsPerThread; ++j) {
            const int bin = bins - 1 - (static_cast<int>(threadIdx.x) * kBinsPerThread + j);
            counts[j]     = bin >= 0 ? hist[bin] : 0;
            owned += counts[j];
        }
        int above = 0;
        Scan(scan_storage).ExclusiveSum(owned, above);
        const int need = remaining;
        __syncthreads();
        if (above < need && above + owned >= need) {
#pragma unroll
            for (int j = 0; j < kBinsPerThread; ++j) {
                if (above < need && above + counts[j] >= need) {
                    const int bin = bins - 1 - (static_cast<int>(threadIdx.x) * kBinsPerThread + j);
                    prefix |= static_cast<unsigned long long>(bin) << shift;
                    if (digit == 0) coarse_count = above + counts[j];
                    remaining = need - above;
                }
                above += counts[j];
            }
        }
        prefix_mask |= static_cast<unsigned long long>(bins - 1) << shift;
        __syncthreads();
    }

    // The key is unique, so exactly `top` keys are at or above the threshold.
    const unsigned long long threshold = prefix;
    logprob_stripes(x, 0, token_domain, [&](__nv_bfloat16 raw, int v, bool live) {
        if (live) {
            const unsigned long long key = logprob_key(raw, v);
            if (key >= threshold) {
                const int slot = atomicAdd(&picked_count, 1);
                if (slot < kMaximumTopLogprobs) { picked[slot] = key; }
            }
        }
    });
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    TokenLogprobs& result = out[row];
    const int count       = min(picked_count, top);
    for (int i = 1; i < count; ++i) {
        const unsigned long long key = picked[i];
        int j                        = i - 1;
        while (j >= 0 && picked[j] < key) {
            picked[j + 1] = picked[j];
            --j;
        }
        picked[j + 1] = key;
    }
    for (int i = 0; i < count; ++i) {
        const int id      = logprob_key_id(picked[i]);
        result.ids[i]     = id;
        result.values[i]  = logprob_value(x[id]) - lse;
    }
    result.count = count;
}

// An explicit request for 2..5 alternatives can store one exact
// top list per group in the output itself. Groups contain the warp
// indices having the same low bits, preserving the original sum tree.
template <int K, int Groups>
__global__ void logprob_lists(const __nv_bfloat16* logits, int pitch, int domain,
                              TokenLogprobs* out) {
    constexpr int Warps = 32 / Groups;
    static_assert(Groups * K <= kMaximumTopLogprobs && 2 * Groups <= kMaximumTopLogprobs);
    using Key = unsigned long long;
    __shared__ float maxima[Warps], sums[Warps];
    __shared__ Key keys[Warps * K];
    const int row = blockIdx.y, group = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first  = (group + warp * Groups) * 32 + lane;
    const auto* x    = logits + static_cast<std::int64_t>(row) * pitch;
    unsigned best[K] = {};
    float m = -CUDART_INF_F, s = 0.0f;
    const auto visit = [&](int id) {
        const auto raw    = x[id];
        const float value = logprob_value(raw);
        const auto key    = logprob_key(raw, id);
        unsigned packed   = (static_cast<unsigned>(key >> 10) << 5) | (31u - lane);
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const auto carry = min(best[k], packed);
            best[k]          = max(best[k], packed);
            packed           = carry;
        }
        const float p = value == -CUDART_INF_F ? 0.0f : expf(-fabsf(value - m));
        s             = value > m ? s * p + 1.0F : s + p;
        m             = fmaxf(m, value);
    };
    constexpr int Width = 8;
    int id              = first;
    for (; id + (Width - 1) * kLogprobBlock < domain; id += Width * kLogprobBlock) {
#pragma unroll
        for (int i = 0; i < Width; ++i) visit(id + i * kLogprobBlock);
    }
    for (; id < domain; id += kLogprobBlock) visit(id);
    for (int d = 16; d; d /= 2) {
        logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, d),
                      __shfl_down_sync(0xffffffffu, s, d));
    }
    if (!lane) {
        maxima[warp] = m;
        sums[warp]   = s;
    }
#pragma unroll
    for (int i = 0; i < K; ++i) {
        unsigned largest = best[0];
// NINFERNO-SPECIAL(arch:sm80): redux.sync is available on SM80 and newer.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        largest = __reduce_max_sync(0xffffffffu, largest);
#else
#    pragma unroll
        for (int d = 16; d; d /= 2)
            largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, d));
#endif
        if (!lane) {
            const unsigned mid = 31 - (first >> 5);
            keys[K * warp + i] =
                (static_cast<Key>(largest >> 5) << 10) | (mid << 5) | (largest & 31u);
        }
        bool chosen = best[0] == largest;
#pragma unroll
        for (int j = 0; j < K - i - 1; ++j)
            if (chosen) best[j] = best[j + 1];
    }
    __syncthreads();
    if (!warp) {
        m = maxima[lane % Warps];
        s = sums[lane % Warps];
        for (int d = Warps / 2; d; d /= 2)
            logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, d),
                          __shfl_down_sync(0xffffffffu, s, d));
        if (!lane) {
            out[row].values[2 * group]     = m;
            out[row].values[2 * group + 1] = s;
        }
    }
    if (threadIdx.x < K * Warps) {
        const auto mine = keys[threadIdx.x];
        unsigned rank   = 0;
#pragma unroll
        for (int j = 0; j < K * Warps; ++j) rank += keys[j] > mine;
        if (rank < K) out[row].ids[group * K + rank] = logprob_key_id(mine);
    }
}

template <int K, int Groups>
__global__ void logprob_finish_lists(const __nv_bfloat16* logits, int pitch, int domain,
                                     const int* sampled, int wanted, TokenLogprobs* out) {
    const int row = blockIdx.x, lane = threadIdx.x;
    auto& result  = out[row];
    const auto* x = logits + static_cast<std::int64_t>(row) * pitch;
    float m = -CUDART_INF_F, s = 0.0f;
    if (lane < Groups) {
        m = result.values[lane * 2];
        s = result.values[lane * 2 + 1];
    }
    const int id   = lane < Groups * K ? result.ids[lane] : 0;
    const auto key = lane < Groups * K ? logprob_key(x[id], id) : 0ull;
    int rank       = 0;
#pragma unroll
    for (int i = 0; i < Groups * K; ++i) rank += __shfl_sync(0xffffffffu, key, i) > key;
    for (int d = Groups / 2; d; d /= 2)
        logprob_merge(m, s, __shfl_down_sync(0xffffffffu, m, d),
                      __shfl_down_sync(0xffffffffu, s, d));
    const float lse = __shfl_sync(0xffffffffu, m + logf(s), 0);
    __syncwarp();
    if (lane >= wanted && lane < Groups * K) result.ids[lane] = 0;
    if (lane >= wanted && lane < 2 * Groups) result.values[lane] = 0.0f;
    if (rank < wanted) {
        result.ids[rank]    = id;
        result.values[rank] = logprob_value(x[id]) - lse;
    }
    if (!lane) {
        const int seen = sampled[row];
        result.count   = wanted;
        result.sampled = seen >= 0 && seen < domain ? logprob_value(x[seen]) - lse : -CUDART_INF_F;
    }
}

} // namespace ninferno::ops
