// Kernels of ninferno/ops/pruned_head.h: a head's Q6 copy with its rows' errors, a column's bar,
// the rows that reach it in any column, and their logits.
//
// The bound, roundings included. Let u = 2^-22, four times the FP32 unit roundoff (a tensor core
// may round inside a product of sixteen), and g = k u: whatever its order, a computed sum of k
// products lies within g |a| |h| of <a, h>. With rnd() the rounding to BF16, which is monotone, a
// logit of the head is rnd(s) with s <= <w, h> + g |w| |h|, and the copy's is
// a = rnd(s'), s' >= <q, h> - g |q| |h|, |s'| <= |a| / (1 - 2^-8). So
//
//     s  <=  a + |a| 2^-8 / (1 - 2^-8) + (|e| + g |w| + g |q|) |h|  =:  top(row, column).
//
// fill_head_bound() stores the bracket. The bar comes from k rows' products computed here: their
// logits are at least rnd(d - 2 g |w| |h|), and the lowest of these is B. A row with
// rnd(top) < B is below the k-th best strictly, so a tie is never left out. A comparison with NaN
// is false and keeps the row, so a column with a value that is not finite keeps them all.
#include "ops/pruned_head/pruned_head_launch.h"

#include "core/device.h"
#include "ninferno/ops/head_copy_price.h"
#include "ops/common/math.h"
#include "ops/common/warp.cuh"
#include "ops/generic/generic_gemm.cuh"
#include "ops/kernel/logit_softcap.cuh"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr float kSumRoundoff = 0x1p-22F;
// 2^-8 / (1 - 2^-8), and room for the roundings of top() itself.
constexpr float kCopyRoundoff = 0.00393F;
constexpr unsigned kLowest    = 0xff7fff7fU; // two BF16, the lowest finite value

constexpr int kBoundThreads = 256; // eight rows, a warp each
constexpr int kGroup        = 64;  // values a scale
constexpr int kBarThreads   = 256;
constexpr int kBarWarps     = kBarThreads / 32;
constexpr int kBarEach      = 4; // rows a thread of it offers
// Four rows a thread: one vector of errors and one of a column's logits.
constexpr int kMarkThreads = 128;
constexpr int kMarkRows    = 4;
constexpr int kVector      = 8; // BF16 values a 16-byte load

__device__ __forceinline__ float bf16_low(unsigned pair) { return __uint_as_float(pair << 16); }

__device__ __forceinline__ float bf16_high(unsigned pair) {
    return __uint_as_float(pair & 0xffff0000U);
}

__device__ __forceinline__ unsigned word_of(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffU, v, offset);
    return v;
}

__device__ __forceinline__ unsigned warp_or(unsigned v) {
    for (int offset = 16; offset > 0; offset >>= 1) v |= __shfl_xor_sync(0xffffffffU, v, offset);
    return v;
}

// ---- the copy ---------------------------------------------------------------------------------

__device__ __forceinline__ int copy_code(float w, float scale) {
    return scale > 0.0F ? static_cast<int>(rintf(fminf(fmaxf(w / scale, -32.0F), 31.0F))) : 0;
}

__global__ __launch_bounds__(kBoundThreads) void head_bound_kernel(const __nv_bfloat16* head,
                                                                   int rows, int k,
                                                                   HeadBoundPlanes out) {
    const int lane         = threadIdx.x & 31;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * (kBoundThreads / 32) +
                             static_cast<int>(threadIdx.x >> 5);
    if (row >= rows) return;
    float error = 0.0F, norm = 0.0F;
    for (int g = 0; g < k / kGroup; ++g) {
        const __nv_bfloat16* at = head + row * k + g * kGroup + 2 * lane;
        const float w[2]        = {__bfloat162float(at[0]), __bfloat162float(at[1])};
        float peak              = fmaxf(fabsf(w[0]), fabsf(w[1]));
        for (int offset = 16; offset > 0; offset >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffU, peak, offset));
        // The least squares of a few steps: a group's outlier may be cut.
        float best = CUDART_INF_F;
        __half scale{};
        for (int step = 0; step < 6; ++step) {
            const __half trial =
                __float2half(peak * (1.0F - 0.08F * static_cast<float>(step)) / 31.5F);
            const float s   = __half2float(trial);
            const float d0  = w[0] - s * static_cast<float>(copy_code(w[0], s));
            const float d1  = w[1] - s * static_cast<float>(copy_code(w[1], s));
            const float sum = warp_sum(d0 * d0 + d1 * d1);
            if (sum < best) {
                best  = sum;
                scale = trial;
            }
        }
        error += best;
        norm += warp_sum(w[0] * w[0] + w[1] * w[1]);
        const float s                = __half2float(scale);
        const unsigned c0            = static_cast<unsigned>(copy_code(w[0], s));
        const unsigned c1            = static_cast<unsigned>(copy_code(w[1], s));
        const std::int64_t group     = row * out.groups + g;
        out.codes[group * 32 + lane] = static_cast<std::uint8_t>((c0 & 15U) | ((c1 & 15U) << 4));
        // The codes' top two bits, in the values' order: eight lanes a word.
        const unsigned high = ((c0 >> 4) & 3U) | (((c1 >> 4) & 3U) << 2);
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            const unsigned bits = warp_or(lane / 8 == word ? high << (4 * (lane % 8)) : 0U);
            if (lane == 0) reinterpret_cast<unsigned*>(out.high)[group * 4 + word] = bits;
        }
        if (lane == 0) reinterpret_cast<__half*>(out.scales)[group] = scale;
    }
    if (lane != 0) return;
    // |q| <= |w| + |e|. The last factor covers the roundings of these sums, of top()'s and of |h|.
    const float e   = sqrtf(error);
    const float sum = static_cast<float>(k) * kSumRoundoff * (2.0F * sqrtf(norm) + e);
    out.errors[row] = (e + sum) * 1.001F;
}

// ---- the bar ----------------------------------------------------------------------------------

__device__ __forceinline__ unsigned bf16_before(unsigned bits) {
    return (bits & 0x7fffU) == 0U ? 0x8001U : (bits & 0x8000U) != 0 ? bits + 1U : bits - 1U;
}

__device__ __forceinline__ unsigned softcapped(unsigned bits, float cap) {
    return __bfloat16_as_ushort(
        __float2bfloat16_rn(softcap_value(bf16_low(bits), cap, 1.0F / cap)));
}

// Every FP32 below it rounds to a BF16 logit that is read as less than rnd(v): it lies between two
// neighbours in BF16, the upper of which is rnd(v) or, under a softcap, the least logit that the
// cap makes the same value of. -inf where the cap has made one value of very many.
__device__ __forceinline__ float below_logit(float v, float softcap) {
    unsigned bits = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    unsigned prev = bf16_before(bits);
    if (softcap > 0.0F) {
        const unsigned read = softcapped(bits, softcap);
        for (int step = 0; softcapped(prev, softcap) == read; ++step) {
            if (step == 256) return -CUDART_INF_F;
            bits = prev;
            prev = bf16_before(bits);
        }
    }
    return 0.5F * (bf16_low(bits) + bf16_low(prev));
}

// Whether a lane's penalties and bias leave a token's logit as it is in every column of the lane's
// round. Such a token's adjusted logit is its raw one.
__device__ __forceinline__ bool unadjusted(const PrunedHeadCall& a, const SamplingConfig& cfg,
                                           int column, int token) {
    if (cfg.logit_bias != nullptr && cfg.logit_bias[token] != 0.0F) return false;
    if (sampling_uses_counts(cfg)) {
        if (cfg.token_counts != nullptr && cfg.token_counts[token] != 0) return false;
        const int first = column - column % a.reading.lane_columns;
        for (int i = 0; i < a.reading.lane_columns; ++i)
            if (a.reading.ids[first + i] == token) return false;
    }
    return true;
}

// Whether a token's logit is overwritten before the reading (HeadReading::suppressed).
__device__ __forceinline__ bool suppressed(const HeadReading& reading, int token) {
    for (int i = 0; i < reading.suppressed_count; ++i)
        if (reading.suppressed[i] == token) return true;
    return false;
}

__device__ __forceinline__ bool needs_every_row(const SamplingConfig& cfg) {
    return cfg.logprobs >= 0 || cfg.token_mask != nullptr || cfg.repetition_penalty < 1.0F ||
           cfg.presence_penalty < 0.0F || cfg.frequency_penalty < 0.0F;
}

// One unbounded column marks the entire token domain. Check just the first
// request. Above the existing full-head threshold the list is never read.
// Publish the count nonetheless, so that credit and rest evolve as before.
__device__ __forceinline__ bool forced_head(const PrunedHeadCall& a) {
    return a.reading.configs && needs_every_row(a.reading.configs[0]) &&
           kLoneHeadRow * static_cast<float>(a.reading.token_domain) / static_cast<float>(a.rows) >
               1.0F;
}

// Preserve the strict scalar >0 comparison, including for nonfinite
// values. Read complete aligned vectors in flight and visit the two
// short scalar ends separately when the bias table is displaced.
__device__ __noinline__ bool bar_positive_bias(const float* bias, int rows) {
    constexpr int stripes = 8;
    const int tid         = threadIdx.x;
    const int prefix  = min(rows, (4 - int((reinterpret_cast<std::uintptr_t>(bias) >> 2) & 3)) & 3);
    const int vectors = (rows - prefix) / 4;
    const auto* data  = reinterpret_cast<const float4*>(bias + prefix);
    float peak        = 0.0F;
    for (int base = 0; base < vectors; base += stripes * kBarThreads) {
#pragma unroll
        for (int i = 0; i < stripes; ++i) {
            const int index = base + tid + i * kBarThreads;
            if (index < vectors) {
                const float4 v = data[index];
                peak           = fmaxf(peak, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
        }
    }
    const int tail = prefix + 4 * vectors + tid;
    if (tid < prefix) peak = fmaxf(peak, bias[tid]);
    if (tail < rows) peak = fmaxf(peak, bias[tail]);
    return peak > 0.0f;
}

// One CTA a column: of each thread's rows the best few by the copy, of these the best `cap`, and
// the least of those rows' products with the head. Any rows give a bar; the nearer they are to the
// column's `cap` best, the higher it is. A lane that reports log probabilities or has a token
// mask keeps every row, and so does one that may raise a logit, which the bound does not hold for.
template <int Each>
__global__ __launch_bounds__(kBarThreads) void head_bar_kernel(PrunedHeadCall a) {
    static_assert(Each == 4 && kBarThreads == 256);
    __shared__ int order[kBarThreads * Each];
    __shared__ int lists[(2 * kBarWarps - 2) * kSamplerCandidateCap];
    __shared__ int seeds[kSamplerCandidateCap];
    __shared__ float part[kBarWarps];
    __shared__ int unsafe;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int column = blockIdx.x;
    if (*a.rest > 0) { // another CTA's count of it may be a round behind: its bar is not read
        if (tid == 0 && column == 0) {
            *a.count = -1;
            *a.rest -= 1;
        }
        return;
    }
    if (forced_head(a)) {
        if (tid == 0 && column == 0) *a.count = a.reading.token_domain;
        return;
    }
    if (tid == 0) {
        unsafe = 0;
        if (column == 0) *a.count = 0;
    }
    SamplingConfig cfg;
    if (a.reading.configs != nullptr) cfg = a.reading.configs[column / a.reading.lane_columns];
    const bool adjusts = sampling_has_penalties(cfg);
    const int cap =
        cfg.temperature > 0.0F ? sampling_candidate_cap(cfg, a.reading.token_domain) : 1;
    __syncthreads();
    if (needs_every_row(cfg)) { unsafe = 1; }
    if (cfg.logit_bias != nullptr) {
        const bool positive = bar_positive_bias(cfg.logit_bias, a.reading.token_domain);
        if (positive) unsafe = 1;
    }

    const int* turns     = a.best + static_cast<std::int64_t>(column) * a.turns;
    int best[Each], row[Each];
#pragma unroll
    for (int i = 0; i < Each; ++i) {
        best[i] = INT_MIN;
        row[i]  = -1;
    }
    const auto keep = [&](int value, int token) {
#pragma unroll
        for (int i = 0; i < Each; ++i) {
            if (value <= best[i]) continue;
            const int lower = best[i], of = row[i];
            best[i] = value;
            row[i]  = token;
            value   = lower;
            token   = of;
        }
    };
    if (!adjusts && a.reading.suppressed_count == 0) {
        // Every row may be taken: no look at a list keeps the loads apart. Four turns a vector, and
        // of equal logits the first turn's stays.
        for (int first = 4 * tid; first < a.turns; first += 4 * kBarThreads) {
            const int4 v      = *reinterpret_cast<const int4*>(turns + first);
            const int items[] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int token = (first + j) * 16 + (items[j] & 15);
                if (items[j] > best[Each - 1] && token < a.reading.token_domain) {
                    keep(items[j], token);
                }
            }
        }
    } else {
        constexpr int kAhead = 8;
        for (int first = 4 * tid; first < a.turns; first += kAhead * 4 * kBarThreads) {
            int4 v[kAhead];
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                const int at = first + j * 4 * kBarThreads;
                v[j]         = at < a.turns ? *reinterpret_cast<const int4*>(turns + at)
                                            : make_int4(INT_MIN, INT_MIN, INT_MIN, INT_MIN);
            }
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int value = i == 0 ? v[j].x : i == 1 ? v[j].y : i == 2 ? v[j].z : v[j].w;
                    const int turn  = first + j * 4 * kBarThreads + i;
                    const int token = turn * 16 + (value & 0xffff);
                    if (value > best[Each - 1] && token < a.reading.token_domain &&
                        !suppressed(a.reading, token) &&
                        (!adjusts || unadjusted(a, cfg, column, token))) {
                        keep(value, token);
                    }
                }
            }
        }
    }
    // One comparison ranks the threads' rows, the lower thread first among equals: ranked() leaves
    // bits 4 to 15 free, so the place moves up, and the thread and its row's number, counted down,
    // go below it.
    static_assert(kBarThreads * Each <= 4096);
    int key[Each];
#pragma unroll
    for (int i = 0; i < Each; ++i)
        key[i] = (best[i] & ~0xffff) | ((best[i] & 15) * (kBarThreads * Each)) |
                 ((kBarThreads - 1 - tid) * Each + Each - 1 - i);
    if (cap == 1) {
        // Only the largest key survives. The norm barrier below also publishes the
        // eight warp winners. Flip the sign bit for the unsigned reduction.
        const unsigned winner = lanes_max<0xffffffffU>(static_cast<unsigned>(key[0]) ^ 0x80000000U);
        if (lane == 0) order[warp] = static_cast<int>(winner ^ 0x80000000U);
    } else {
#pragma unroll
        for (int i = 0; i < Each; ++i) order[tid * Each + i] = row[i];
    }

    const auto* h =
        static_cast<const __nv_bfloat16*>(a.hidden) + static_cast<std::int64_t>(column) * a.k;
    float square = 0.0F;
    for (int i = tid; i < a.k; i += kBarThreads) {
        const float x = __bfloat162float(h[i]);
        square += x * x;
    }
    square = warp_sum(square);
    if (lane == 0) part[warp] = square;
    __syncthreads();
    float norm = 0.0F;
#pragma unroll
    for (int w = 0; w < kBarWarps; ++w) norm += part[w];
    norm = sqrtf(norm);

    if (cap == 1) {
        int winner = order[0];
#pragma unroll
        for (int w = 1; w < kBarWarps; ++w) winner = max(winner, order[w]);
        if (key[0] == winner) seeds[0] = row[0];
    } else {
        // Sort the even lists down and the odd ones up. The slot in a key
        // is unique even for a missing row, so ties retain their old order.
#pragma unroll
        for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
            for (int delta = width / 2; delta; delta /= 2) {
                const bool low = bool(lane & width) != bool(lane & delta);
#pragma unroll
                for (int i = 0; i < Each; ++i) {
                    const int peer = __shfl_xor_sync(0xffffffffU, key[i], delta);
                    key[i]         = low != bool(i & 1) ? min(peer, key[i]) : max(peer, key[i]);
                }
            }
        }
        // Two descending lists of 64. Reverse the second, discard the lower
        // half and merge the surviving run with the other warps' runs.
        sampling_order_run(key[0], key[1]);
        sampling_order_run(key[2], key[3]);
        int lo = max(key[0], __shfl_xor_sync(0xffffffffU, key[3], 31));
        int hi = max(key[1], __shfl_xor_sync(0xffffffffU, key[2], 31));
        sampling_order_run(lo, hi);
        sampling_merge_lists<kBarWarps>(lists, lo, hi);
        if (warp == 0) {
            constexpr int mask = kBarThreads * Each - 1;
            if (lane < cap) seeds[lane] = order[~lo & mask];
            if (lane + 32 < cap) seeds[lane + 32] = order[~hi & mask];
        }
    }
    __syncthreads();
    if (lane == 0) part[warp] = CUDART_INF_F;
    __syncthreads();

    const auto* head = reinterpret_cast<const __nv_bfloat16*>(a.head.codes);
    float least      = CUDART_INF_F;
    for (int s = warp; s < cap; s += kBarWarps) {
        const int seed = seeds[s];
        if (seed < 0) {
            unsafe = 1;
            break;
        }
        const __nv_bfloat16* w = head + static_cast<std::int64_t>(seed) * a.k;
        float dot = 0.0F, own = 0.0F;
        for (int i = lane * kVector; i < a.k; i += 32 * kVector) {
            const uint4 p = *reinterpret_cast<const uint4*>(w + i);
            const uint4 q = *reinterpret_cast<const uint4*>(h + i);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned x = word_of(p, j), y = word_of(q, j);
                dot += bf16_low(x) * bf16_low(y) + bf16_high(x) * bf16_high(y);
                own += bf16_low(x) * bf16_low(x) + bf16_high(x) * bf16_high(x);
            }
        }
        dot = warp_sum(dot);
        own = warp_sum(own);
        // 2 g |w| |h|, with room for its own roundings. A NaN makes `least` one for good.
        const float logit =
            dot - 2.01F * static_cast<float>(a.k) * kSumRoundoff * sqrtf(own) * norm;
        least = logit >= least ? least : logit;
    }
    if (lane == 0) part[warp] = least;
    __syncthreads();
    if (tid != 0) return;
    float bar = part[0];
#pragma unroll
    for (int w = 1; w < kBarWarps; ++w) bar = part[w] >= bar ? bar : part[w];
    a.norms[column] = norm;
    a.bars[column]  = unsafe != 0 ? -CUDART_INF_F : below_logit(bar, a.reading.softcap);
}

// ---- the rows that reach a bar ----------------------------------------------------------------

// Four rows a thread, in every column. Lists the rows that reach a bar, whose logits
// head_rows_kernel computes, and writes the lowest finite value over all.
__global__ __launch_bounds__(kMarkThreads) void head_mark_kernel(PrunedHeadCall a) {
    __shared__ int before[kMarkThreads / 32 + 1];
    if (*a.count < 0 || forced_head(a)) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int first = (static_cast<int>(blockIdx.x) * kMarkThreads + tid) * kMarkRows;
    unsigned mask   = 0;
    if (first < a.rows) {
        auto* logits  = static_cast<__nv_bfloat16*>(a.logits) + first;
        const auto at = [&](int column) {
            return reinterpret_cast<uint2*>(logits + static_cast<std::int64_t>(column) * a.rows);
        };
        const float4 e               = *reinterpret_cast<const float4*>(a.errors + first);
        const float error[kMarkRows] = {e.x, e.y, e.z, e.w};
#pragma unroll 4
        for (int t = 0; t < a.columns; ++t) {
            const uint2 v    = *at(t);
            const float norm = a.norms[t], bar = a.bars[t];
#pragma unroll
            for (int i = 0; i < kMarkRows; ++i) {
                const unsigned pair = i < 2 ? v.x : v.y;
                const float value   = (i & 1) == 0 ? bf16_low(pair) : bf16_high(pair);
                const float top     = value + fabsf(value) * kCopyRoundoff + error[i] * norm;
                if (!(top < bar)) mask |= 1U << i;
            }
        }
        // Not in the loop above: a load there would wait for the store before it.
#pragma unroll 4
        for (int t = 0; t < a.columns; ++t) *at(t) = make_uint2(kLowest, kLowest);
        const int inside = a.reading.token_domain - first;
        if (inside < kMarkRows) mask &= inside > 0 ? (1U << inside) - 1U : 0U;
    }
    int own = __popc(mask), upto = own;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const int earlier = __shfl_up_sync(0xffffffffU, upto, offset);
        if (lane >= offset) upto += earlier;
    }
    if (lane == 31) before[warp + 1] = upto;
    __syncthreads();
    if (tid == 0) {
        int total = 0;
#pragma unroll
        for (int w = 1; w <= kMarkThreads / 32; ++w) total += before[w];
        before[0] = total == 0 ? 0 : atomicAdd(a.count, total);
    }
    __syncthreads();
    int slot = before[0] + upto - own;
#pragma unroll
    for (int w = 1; w < kMarkThreads / 32; ++w) slot += w <= warp ? before[w] : 0;
    for (; mask != 0; mask &= mask - 1U) a.kept[slot++] = first + __ffs(mask) - 1;
}

// ---- the products ----------------------------------------------------------------------------

// Sixteen rows against NT token tiles, as rmma_kernel with WarpsK = WK sums them, step for step: a
// warp takes every WK-th K step, then warp 0 adds the others' sums in their order. A cluster of
// `ranks` blocks takes the steps in as many parts, one after another here, and adds up the parts.
// So the bits are that route's, whatever tiles it has (tests/ops/test_pruned_head.cpp). A row
// below zero is none. Warp 0 ends with the sums in `total`: rows `group` and `group` + 8, tokens
// 2 quad and 2 quad + 1 of each tile.
template <class Decoder, int WK, int NT, bool Whole = false>
__device__ __forceinline__ void tile_sums(const generic::GemmArgs& args, const int (&row)[2],
                                          const __nv_bfloat16* const (&col)[NT], int ranks,
                                          float (*partial)[NT][4][32], float (&total)[NT][4]) {
    using Run           = typename Decoder::Run;
    constexpr int kStep = 4 * Decoder::kRun;
    constexpr int kMmas = Decoder::kRun / 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, quad = lane & 3;
    const int steps = args.k / kStep;
    Run ring[Whole ? 4 : 2][1][1][2];
    const auto fetch = [&](Run(&slot)[1][1][2], int step) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
            slot[0][0][h] = (!Whole && row[h] < 0)
                                ? Decoder::zero()
                                : Decoder::load(args, row[h], step * kStep + quad * Decoder::kRun);
    };
#pragma unroll 1
    for (int rank = 0; rank < ranks; ++rank) {
        const int first = steps * rank / ranks + warp, end = steps * (rank + 1) / ranks;
        float acc[1][1][NT][4] = {};
        const auto compute     = [&](const Run(&slot)[1][1][2], int step) {
            generic::mma_step<Decoder, NT, kMmas, 1, 1>(acc, slot, col, step * kStep, quad, args.k);
        };
        if constexpr (Whole) {
            // Four token tiles give a step's MMAs enough to do, so four steps' loads go out
            // together. The sums take the steps in the same order as below.
#pragma unroll 1
            for (int step = first; step < end; step += 4 * WK) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (step + i * WK < end) fetch(ring[i], step + i * WK);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (step + i * WK < end) compute(ring[i], step + i * WK);
            }
        } else {
            if (first < end) fetch(ring[0], first);
#pragma unroll 1
            for (int step = first; step < end; step += 2 * WK) {
                if (step + WK < end) fetch(ring[1], step + WK);
                compute(ring[0], step);
                if (step + WK >= end) break;
                if (step + 2 * WK < end) fetch(ring[0], step + 2 * WK);
                compute(ring[1], step + WK);
            }
        }
        if constexpr (WK > 1) {
            // Whole has one rank and one turn: nothing was in `partial` before.
            if constexpr (!Whole) { __syncthreads(); }
            if (warp > 0) {
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) partial[warp - 1][n][e][lane] = acc[0][0][n][e];
            }
            __syncthreads();
            if (warp > 0) continue;
#pragma unroll
            for (int w = 0; w < WK - 1; ++w)
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[0][0][n][e] += partial[w][n][e][lane];
        }
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                total[n][e] = rank == 0 ? acc[0][0][n][e] : total[n][e] + acc[0][0][n][e];
    }
}

// A turn's candidate: the upper half of its logit's FP32 bits above its row in the turn, a negative
// logit's magnitude inverted. As an int it orders like the logit: a column may have fewer positive
// logits than a lane reads.
__device__ __forceinline__ int ranked(int row, float logit, int place) {
    const int bits = __float_as_int(logit);
    return row < 0 ? INT_MIN : ((bits ^ ((bits >> 31) & 0x7fffffff)) & ~0xffff) | place;
}

// The copy's product with every row, or the head's with the rows kept (every row where they are too
// many, and in a round that sits the bound out). The rows are dealt to the CTAs sixteen a turn: a
// graph fixes the grid, not their count. WK * 32 threads, sixteen warps' worth of them an SM.
template <class Decoder, int WK, int NT, bool Whole = false>
__global__ __launch_bounds__(WK * 32, 16 / WK) void head_rows_kernel(PrunedHeadCall a, int ranks) {
    constexpr bool kCopy = !std::is_same_v<Decoder, generic::Bf16Decoder>;
    // Whole: the copy's rows are whole turns, and launch_rows gives each a CTA. So a CTA has one
    // turn, and no row is missing.
    static_assert(!Whole || (kCopy && NT == 4));
    __shared__ float partial[WK > 1 ? WK - 1 : 1][NT][4][32];
    if (kCopy && (*a.rest > 0 || forced_head(a))) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int quad = lane & 3, group = lane >> 2;
    const int token0 = static_cast<int>(blockIdx.y) * NT * 8;
    // All rows are quicker than most of them, which lie alone.
    const int kept                   = *a.count;
    const float cost = kLoneHeadRow * static_cast<float>(kept) / static_cast<float>(a.rows);
    const bool all   = kCopy || kept < 0 || cost > 1.0F;
    [[maybe_unused]] const int count = all ? a.rows : kept;
    if (!kCopy && kept >= 0 && blockIdx.x + blockIdx.y + threadIdx.x == 0) {
        const float credit = *a.credit + a.leaves - fminf(cost, 1.0F);
        if (credit < 0.0F) {
            *a.rest  = *a.pause;
            *a.pause = min(2 * *a.pause + 1, kRestRounds);
        } else if (credit >= kMostCredit) {
            *a.pause /= 2;
        }
        *a.credit = fminf(fmaxf(credit, 0.0F), kMostCredit);
    }
    const auto* x = static_cast<const __nv_bfloat16*>(a.hidden);
    const __nv_bfloat16* col[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int token = token0 + n * 8 + group;
        col[n]          = token < a.columns ? x + static_cast<std::int64_t>(token) * a.k : nullptr;
    }
    for (int turn = blockIdx.x; Whole || turn * 16 < count; turn += gridDim.x) {
        int row[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int at = turn * 16 + h * 8 + group;
            row[h]       = Whole ? at : at >= count ? -1 : all ? at : a.kept[at];
        }
        float total[NT][4];
        tile_sums<Decoder, WK, NT, Whole>(kCopy ? a.copy : a.head, row, col, kCopy ? 1 : ranks,
                                          partial, total);
        if (warp > 0) {
            if constexpr (Whole) { return; }
            continue;
        }
        if constexpr (kCopy) {
            // The best of the sixteen rows in each column, for head_bar_kernel.
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int token = token0 + n * 8 + 2 * quad + t;
                    int best        = max(ranked(row[0], total[n][t], group),
                                          ranked(row[1], total[n][2 + t], group + 8));
#pragma unroll
                    for (int offset = 4; offset < 32; offset *= 2)
                        best = max(best, __shfl_xor_sync(0xffffffffU, best, offset));
                    if (group == 0 && token < a.columns)
                        a.best[static_cast<std::int64_t>(token) * a.turns + turn] = best;
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int token = token0 + n * 8 + 2 * quad + (e & 1);
                if (row[e >> 1] < 0 || token >= a.columns) continue;
                static_cast<__nv_bfloat16*>(
                    a.logits)[static_cast<std::int64_t>(token) * a.rows + row[e >> 1]] =
                    __float2bfloat16_rn(total[n][e]);
            }
        }
        if constexpr (Whole) { return; }
    }
}

template <class Decoder, int WK>
void launch_rows(const PrunedHeadCall& call, int ranks, int sm_count, cudaStream_t stream) {
    constexpr bool kCopy = !std::is_same_v<Decoder, generic::Bf16Decoder>;
    const auto launch    = [&](auto kernel, int tiles) {
        const unsigned y = static_cast<unsigned>(div_up(call.columns, tiles * 8));
        // Every row is a turn of the copy's; of the kept rows, enough CTAs that all rows fill the
        // SMs.
        const int turns    = div_up(call.rows, 16);
        const int resident = div_up(2048 / (WK * 32) * sm_count, static_cast<int>(y));
        const unsigned x   = static_cast<unsigned>(kCopy ? turns : std::min(turns, resident));
        kernel<<<dim3(x, y), WK * 32, 0, stream>>>(call, ranks);
        CUDA_CHECK(cudaGetLastError());
    };
    if (call.columns <= 8) {
        launch(head_rows_kernel<Decoder, WK, 1>, 1);
    } else if (call.columns <= 16) {
        launch(head_rows_kernel<Decoder, WK, 2>, 2);
    } else {
        launch(head_rows_kernel<Decoder, WK, 4>, 4);
    }
}

// The copy's product, in any order of its sums.
void launch_copy(const PrunedHeadCall& call, HeadCopyTile tile, int sm_count, cudaStream_t stream) {
    using Copy = generic::GroupwiseG64Decoder<6>;
    if (!tile.whole_turns) {
        return tile.warps == 8 ? launch_rows<Copy, 8>(call, 1, sm_count, stream)
                               : launch_rows<Copy, 4>(call, 1, sm_count, stream);
    }
    const auto launch = [&](auto kernel) {
        kernel<<<static_cast<unsigned>(call.rows / 16), tile.warps * 32, 0, stream>>>(call, 1);
        CUDA_CHECK(cudaGetLastError());
    };
    if (tile.warps == 2) {
        launch(head_rows_kernel<Copy, 2, 4, true>);
    } else {
        launch(head_rows_kernel<Copy, 4, 4, true>);
    }
}

} // namespace

void head_bound_launch(const void* head, std::int32_t rows, std::int32_t k,
                       const HeadBoundPlanes& out, cudaStream_t stream) {
    head_bound_kernel<<<static_cast<unsigned>(div_up(rows, kBoundThreads / 32)), kBoundThreads, 0,
                        stream>>>(static_cast<const __nv_bfloat16*>(head), rows, k, out);
    CUDA_CHECK(cudaGetLastError());
}

void pruned_head_launch(const PrunedHeadCall& call, SumOrder order, HeadCopyTile copy, int sm_count,
                        cudaStream_t stream) {
    launch_copy(call, copy, sm_count, stream);
    head_bar_kernel<kBarEach>
        <<<static_cast<unsigned>(call.columns), kBarThreads, 0, stream>>>(call);
    CUDA_CHECK(cudaGetLastError());
    head_mark_kernel<<<static_cast<unsigned>(div_up(call.rows, kMarkThreads * kMarkRows)),
                       kMarkThreads, 0, stream>>>(call);
    CUDA_CHECK(cudaGetLastError());
    using Head = generic::Bf16Decoder;
    switch (order.k_warps) {
    case 1:
        return launch_rows<Head, 1>(call, order.ranks, sm_count, stream);
    case 2:
        return launch_rows<Head, 2>(call, order.ranks, sm_count, stream);
    case 4:
        return launch_rows<Head, 4>(call, order.ranks, sm_count, stream);
    case 8:
        return launch_rows<Head, 8>(call, order.ranks, sm_count, stream);
    default:
        return launch_rows<Head, 16>(call, order.ranks, sm_count, stream);
    }
}

} // namespace ninferno::ops::detail
