// Implements: include/ninferno/ops/logits_top16.h
// One CTA per column. A second row from a stripe only matters if it
// ranks ahead of the sixteenth best stripe winner.
#include "ops/launcher/logits_top16.h"

#include "core/device.h"
#include "ops/common/score_id_order.cuh"
#include "ops/common/top16.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kTop   = 16;
constexpr int kBlock = 512;

using Key = std::uint64_t;

__device__ __forceinline__ Key read_key(const __nv_bfloat16* source, unsigned row) {
    return score_id_order_key(__bfloat162float(source[row]), static_cast<int>(row));
}

// Run only in a warp with multiple possible picks in its stripe. Each half
// warp accumulates a descending list, merging sixteen new rows at a time.
template <bool Paired>
__device__ __forceinline__ Key rescan(const __nv_bfloat16* source, unsigned first, unsigned rows,
                                      int lane) {
    Key best = 0;
    for (unsigned base = first; base < rows; base += 32 * kBlock) {
        const unsigned row =
            Paired ? base + (lane / 2) * (2 * kBlock) + (lane & 1U) : base + lane * kBlock;
        const Key other    = top16::sort<true>(row < rows ? read_key(source, row) : Key(0));
        best               = top16::finish(best > other ? best : other);
    }
    const auto peer = __shfl_xor_sync(0xffffffffU, best, 31);
    return top16::finish(best > peer ? best : peer);
}

__device__ __forceinline__ Key top16_column(const __nv_bfloat16* source, unsigned rows) {
    static_assert(kBlock / 32 == kTop);
    __shared__ Key scratch[kBlock * 2];
    __shared__ Key finalists[kTop];
    __shared__ Key runners[kBlock];
    const unsigned tid = threadIdx.x;
    if (rows <= kBlock) {
        const auto x = tid < rows ? read_key(source, tid) : Key(0);
        return top16::reduce<kBlock / kTop>(top16::sort(x), scratch);
    }
    Key best = 0, second = 0;
    const bool paired =
        rows <= kBlock * 65536 && (reinterpret_cast<std::uintptr_t>(source) & 3U) == 0;
    if (paired) {
        // A lane takes a pair at a time. Its local row is twice the pair's
        // ordinal plus the half, so adjacent ties still fall to the lower id.
        unsigned first = 0, next = 0;
        const auto add = [&](unsigned bits, unsigned at) {
            const unsigned score = ordered_score_bits(__uint_as_float(bits << 16));
            const unsigned val   = (score & 0xffff0000U) | (0xffffU - at);
            next                 = max(next, min(first, val));
            first                = max(first, val);
        };
        unsigned row = 2 * tid;
#pragma unroll 8
        for (; row + 1 < rows; row += 2 * kBlock) {
            const unsigned pair = *reinterpret_cast<const unsigned*>(source + row);
            const unsigned at   = 2 * (row / (2 * kBlock));
            add(pair, at);
            add(pair >> 16, at + 1);
        }
        if (row < rows) add(__bfloat16_as_ushort(source[row]), 2 * (row / (2 * kBlock)));
        const auto expand = [&](unsigned packed) {
            const unsigned at = (~packed) & 0xffffU;
            const unsigned id = (at / 2 * kBlock + tid) * 2 + (at & 1U);
            return top16::expand(packed, id);
        };
        best   = expand(first);
        second = expand(next);
    } else if (rows <= kBlock * 65536) {
        // The lane's stripe has at most 65536 rows. Compare the ordered
        // BF16 and the inverse stripe-local position as a single word.
        unsigned first = 0, next = 0;
#pragma unroll 8
        for (unsigned row = tid; row < rows; row += kBlock) {
            const unsigned score = ordered_score_bits(__bfloat162float(source[row]));
            const unsigned val   = (score & 0xffff0000U) | (0xffffU - row / kBlock);
            next                 = max(next, min(first, val));
            first                = max(first, val);
        }
        const auto expand = [&](unsigned packed) {
            const unsigned row = ((~packed) & 0xffffU) * kBlock + tid;
            return top16::expand(packed, row);
        };
        best   = expand(first);
        second = expand(next);
    } else {
        for (unsigned row = tid; row < rows; row += kBlock) {
            const Key val   = read_key(source, row);
            const Key lower = best < val ? best : val;
            second          = second < lower ? lower : second;
            best            = best < val ? val : best;
        }
    }
    runners[tid]   = second;
    const auto key = top16::reduce<kBlock / kTop>(top16::sort(best), scratch);
    if (tid < kTop) finalists[tid] = key;
    __syncthreads();

    // Any stripe outside the first sixteen cannot contribute. For each of
    // those sixteen, retain its head alone unless its runner-up can enter.
    const int warp = tid >> 5, lane = tid & 31;
    const Key head      = finalists[warp];
    const int row       = id_from_order_key(head);
    const int first     = (paired ? row / 2 : row) % kBlock;
    const bool multiple = runners[first] > finalists[kTop - 1];
    Key winner          = key;
    if (__syncthreads_or(multiple)) {
        const Key candidate = multiple ? (paired ? rescan<true>(source, first * 2, rows, lane)
                                                 : rescan<false>(source, first, rows, lane))
                                       : (lane == 0 ? head : Key(0));
        if (lane < kTop) runners[warp * kTop + lane] = candidate;
        __syncthreads();
        winner = top16::reduce<kTop>(tid < kTop * kTop ? runners[tid] : Key(0), scratch);
    }
    return winner;
}

__global__ void __launch_bounds__(kBlock)
    logits_top16_kernel(const __nv_bfloat16* __restrict__ logits, std::int32_t physical_rows,
                        std::int32_t valid_rows, std::int32_t* __restrict__ ids,
                        float* __restrict__ scores) {
    const auto column  = static_cast<std::int64_t>(blockIdx.x);
    const auto* source = logits + column * physical_rows;
    const auto rows    = static_cast<unsigned>(valid_rows);
    const unsigned tid = threadIdx.x;
    const auto winner  = top16_column(source, rows);
    if (tid < kTop) {
        const int row            = id_from_order_key(winner);
        ids[column * kTop + tid] = row;
        // Preserve the original sign of a zero logit.
        scores[column * kTop + tid] = __bfloat162float(source[row]);
    }
}

// A candidate excluded from its own range already has sixteen better
// rows in the column. Preserve the global id in every retained key.
template <int Ranges>
__global__ void __launch_bounds__(kBlock)
    logits_top16_ranges(const __nv_bfloat16* logits, int physical_rows, int rows, Key* lists) {
    const int range = blockIdx.x, column = blockIdx.y;
    const int stride   = (rows / Ranges) & ~1;
    const int start    = range * stride;
    const int count    = range + 1 == Ranges ? rows - start : stride;
    const auto* source = logits + static_cast<std::int64_t>(column) * physical_rows + start;
    const auto key     = top16_column(source, count);
    if (threadIdx.x < kTop) {
        const auto row = static_cast<unsigned>(start + id_from_order_key(key));
        lists[(column * Ranges + range) * kTop + threadIdx.x] =
            (key & 0xffffffff00000000ULL) | ~row;
    }
}

template <int Ranges>
__global__ void logits_top16_join(const __nv_bfloat16* logits, int physical_rows, const Key* lists,
                                  std::int32_t* ids, float* scores) {
    __shared__ Key scratch[2 * kTop * Ranges];
    const int col = blockIdx.x, tid = threadIdx.x;
    const auto key = top16::reduce<Ranges>(lists[col * Ranges * kTop + tid], scratch);
    if (tid < kTop) {
        const int row         = id_from_order_key(key);
        ids[col * kTop + tid] = row;
        scores[col * kTop + tid] =
            __bfloat162float(logits[static_cast<std::int64_t>(col) * physical_rows + row]);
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

void logits_top16_ranges_launch(const Tensor& logits, std::int32_t valid_rows, Tensor& ids,
                                Tensor& scores, std::uint64_t* lists, cudaStream_t stream) {
    const int columns = logits.ne[1];
    const auto* src   = static_cast<const __nv_bfloat16*>(logits.data);
    const auto run    = [&]<int Ranges>() {
        logits_top16_ranges<Ranges>
            <<<dim3(Ranges, columns), kBlock, 0, stream>>>(src, logits.ne[0], valid_rows, lists);
        CUDA_CHECK(cudaGetLastError());
        logits_top16_join<Ranges><<<columns, kTop * Ranges, 0, stream>>>(
            src, logits.ne[0], lists, static_cast<std::int32_t*>(ids.data),
            static_cast<float*>(scores.data));
        CUDA_CHECK(cudaGetLastError());
    };
    switch (top16_ranges(columns)) {
    case 16:
        run.template operator()<16>();
        break;
    case 8:
        run.template operator()<8>();
        break;
    case 4:
        run.template operator()<4>();
        break;
    default:
        run.template operator()<2>();
        break;
    }
}

} // namespace ninferno::ops::detail
