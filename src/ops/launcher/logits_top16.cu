// Implements: include/ninferno/ops/logits_top16.h
// One block per column: every thread keeps the sixteen best of its strided rows, sorted; the
// block then takes the best of the 256 x 16 kept entries sixteen times. Where the column allows
// it, a thread reads eight rows with one 16-byte load, two loads in flight (kernel proposal AL:
// the scan is bound by dependent load latency, so fewer, wider loads).
#include "ops/launcher/logits_top16.h"

#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kTop   = 16;
constexpr int kBlock = 256;

// a ranks before b: the larger value, equal values by the lower row (an empty slot, row -1,
// ranks last).
__device__ __forceinline__ bool before(float av, std::int32_t ar, float bv, std::int32_t br) {
    if (br < 0) { return ar >= 0; }
    if (ar < 0) { return false; }
    return av > bv || (av == bv && ar < br);
}

// Keep x (row `row`) among a thread's sixteen best, v[] sorted (ties by the lower row). Every
// index is a constant after unrolling, so v[] and r[] stay in registers: a runtime index (the
// first build's `v[at] = x`) put them in local memory, and the scan then waited on its traffic
// (kernel proposal AL).
__device__ __forceinline__ void keep(float x, std::int32_t row, float (&v)[kTop],
                                     std::int32_t (&r)[kTop]) {
    if (!before(x, row, v[kTop - 1], r[kTop - 1])) { return; }
    bool placed = false;
#pragma unroll
    for (int i = kTop - 1; i > 0; --i) {
        if (!placed) {
            if (before(x, row, v[i - 1], r[i - 1])) {
                v[i] = v[i - 1];
                r[i] = r[i - 1];
            } else {
                v[i]   = x;
                r[i]   = row;
                placed = true;
            }
        }
    }
    if (!placed) {
        v[0] = x;
        r[0] = row;
    }
}

// Row j (0-7) of a 16-byte word of BF16 rows, by selects (no indexed array: that would be local
// memory).
__device__ __forceinline__ float row_of(const uint4& w, int j) {
    const int pair          = j >> 1;
    const unsigned int word = pair == 0 ? w.x : pair == 1 ? w.y : pair == 2 ? w.z : w.w;
    return __uint_as_float((j & 1) != 0 ? (word & 0xFFFF0000U) : (word << 16));
}

// Eight BF16 rows of one 16-byte word, from row `base`; rows at or past `valid` are not read.
// First a bit per row that can enter: not under the warp's floor (sixteen rows of one lane are
// larger), and above this lane's sixteenth (a lane's rows ascend, so an equal value comes later and
// ranks after it). Most words set no bit and cost eight compares; the insertion runs per set bit.
// Before this, the rolled loop over all eight rows copied the 32 registers of v[] and r[] on every
// row (SASS: 30 MOVs ahead of the rejection branch; kernel proposal AL, variant 6).
__device__ __forceinline__ void keep8(const uint4& w, std::int32_t base, std::int32_t valid,
                                      float floor, float (&v)[kTop], std::int32_t (&r)[kTop]) {
    const bool full    = r[kTop - 1] >= 0;
    const float last   = v[kTop - 1];
    unsigned int enter = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = row_of(w, j);
        if (base + j < valid && !(x < floor) && (!full || x > last)) { enter |= 1U << j; }
    }
    while (enter != 0) {
        const int j = __ffs(static_cast<int>(enter)) - 1;
        enter &= enter - 1;
        keep(row_of(w, j), base + j, v, r);
    }
}

__global__ void __launch_bounds__(kBlock)
    logits_top16_kernel(const __nv_bfloat16* __restrict__ logits, std::int32_t physical_rows,
                        std::int32_t valid_rows, std::int32_t* __restrict__ ids,
                        float* __restrict__ scores) {
    __shared__ float values[kBlock * kTop];
    __shared__ std::int32_t rows[kBlock * kTop];
    __shared__ float best_value[kBlock];
    __shared__ std::int32_t best_slot[kBlock];
    const int tid      = static_cast<int>(threadIdx.x);
    const auto column  = static_cast<std::int64_t>(blockIdx.x);
    const auto* source = logits + column * physical_rows;
    float v[kTop];
    std::int32_t r[kTop];
#pragma unroll
    for (int i = 0; i < kTop; ++i) {
        v[i] = -FLT_MAX;
        r[i] = -1;
    }
    // Sixteen-byte words when every column starts 16-byte aligned: the words cover rows up to
    // valid_rows rounded up to 8, inside the physical column.
    const bool wide =
        physical_rows % 8 == 0 && (reinterpret_cast<std::uintptr_t>(logits) & 15U) == 0;
    if (wide) {
        const auto* words         = reinterpret_cast<const uint4*>(source);
        const std::int32_t groups = (valid_rows + 7) / 8;
        // The warp's floor is the largest of its lanes' sixteenth values: that lane holds sixteen
        // rows at or above it, so a smaller row cannot be among the column's sixteen. A lane's own
        // sixteenth rejects too few rows, and a warp then runs the insertion whenever any of its
        // 32 lanes inserts (kernel proposal AL, variant 5). The loop is warp-uniform for the
        // shuffles.
        float floor = -INFINITY;
        for (std::int32_t first = 0; first < groups; first += 2 * kBlock) {
            const std::int32_t g  = first + tid;
            const std::int32_t g2 = g + kBlock;
            const uint4 a         = g < groups ? words[g] : make_uint4(0, 0, 0, 0);
            const uint4 b         = g2 < groups ? words[g2] : make_uint4(0, 0, 0, 0);
            if (g < groups) { keep8(a, g * 8, valid_rows, floor, v, r); }
            if (g2 < groups) { keep8(b, g2 * 8, valid_rows, floor, v, r); }
            // A lane with fewer than sixteen rows kept sets no floor (an empty slot is not a row).
            float lane = r[kTop - 1] >= 0 ? v[kTop - 1] : -INFINITY;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                lane = fmaxf(lane, __shfl_xor_sync(0xFFFFFFFFU, lane, offset));
            }
            floor = lane;
        }
    } else {
        for (std::int32_t row = tid; row < valid_rows; row += kBlock) {
            keep(__bfloat162float(source[row]), row, v, r);
        }
    }
#pragma unroll
    for (int i = 0; i < kTop; ++i) {
        values[tid * kTop + i] = v[i];
        rows[tid * kTop + i]   = r[i];
    }
    // Each thread's head is its next candidate; sixteen rounds of a block-wide best.
    int head = 0;
    __syncthreads();
    for (int k = 0; k < kTop; ++k) {
        const int slot  = tid * kTop + head;
        const bool has  = head < kTop;
        best_value[tid] = has ? values[slot] : -FLT_MAX;
        best_slot[tid]  = has ? slot : -1;
        __syncthreads();
        for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const int a = best_slot[tid], b = best_slot[tid + stride];
                const std::int32_t ar = a >= 0 ? rows[a] : -1;
                const std::int32_t br = b >= 0 ? rows[b] : -1;
                if (before(best_value[tid + stride], br, best_value[tid], ar)) {
                    best_value[tid] = best_value[tid + stride];
                    best_slot[tid]  = b;
                }
            }
            __syncthreads();
        }
        const int won = best_slot[0];
        if (tid == 0) {
            ids[column * kTop + k]    = won >= 0 ? rows[won] : 0;
            scores[column * kTop + k] = won >= 0 ? values[won] : -FLT_MAX;
        }
        if (won >= 0 && won / kTop == tid) { ++head; }
        __syncthreads();
    }
}

} // namespace

void logits_top16_launch(const Tensor& logits, std::int32_t valid_rows, Tensor& ids, Tensor& scores,
                         cudaStream_t stream) {
    const std::int32_t columns = logits.ne[1];
    if (columns == 0) { return; }
    logits_top16_kernel<<<static_cast<unsigned int>(columns), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), logits.ne[0], valid_rows,
        static_cast<std::int32_t*>(ids.data), static_cast<float*>(scores.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
