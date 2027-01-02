// Implements: include/ninferno/ops/draft_choices.h
// One block per tile of a column's rows. A row is one 32-bit key, its BF16 value's rank above its
// place in the tile, so every comparison is an unsigned maximum and equal values fall to the lower
// row. Each thread sorts its sixteen keys and keeps eight, pairs of sorted lists merge over the
// lanes and then the warps, and the tile's best and its sum of exponentials go to its record. The
// block that arrives last at a column merges the records the same way, one list a thread.
#include "ops/launcher/draft_choices.h"

#include "ninferno/ops/draft_choices.h"
#include "ops/common/math.h"
#include "ops/kernel/sampling_device.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail {
namespace {

constexpr int kBlock         = 256;
constexpr int kWarps         = kBlock / 32;
constexpr int kRowsPerThread = kDraftChoiceTile / kBlock;
constexpr int kBest          = kDraftChoices;
static_assert(kBest == 8 && kRowsPerThread == 2 * kBest && kDraftChoiceMaxTiles <= kBlock);

struct CappedColumns {
    int steps;
    float cap;
    float inverse_cap;
};

struct TileRecord {
    std::uint32_t keys[kBest]; // descending; 0 past the tile's rows
    float sum;                 // of exp(value - the first key's value)
    std::uint32_t unused[3];
};

static_assert(sizeof(TileRecord) == kDraftChoiceRecordBytes);

// A key: the value's rank (NaN as -inf, -0 as +0) over 0xffff - place. Never 0, the empty key.
__device__ __forceinline__ std::uint32_t key_of(std::uint32_t bits, std::uint32_t place) {
    if ((bits & 0x7fffu) > 0x7f80u) { bits = 0xff80u; }
    if (bits == 0x8000u) { bits = 0; }
    const std::uint32_t rank = (bits & 0x8000u) != 0 ? ~bits & 0xffffu : bits | 0x8000u;
    return rank << 16 | (0xffffu - place);
}

__device__ __forceinline__ float value_of(std::uint32_t key) {
    const std::uint32_t rank = key >> 16;
    return __uint_as_float(((rank & 0x8000u) != 0 ? rank & 0x7fffu : ~rank & 0xffffu) << 16);
}

__device__ __forceinline__ int place_of(std::uint32_t key) {
    return static_cast<int>(0xffffu - (key & 0xffffu));
}

using Keys = std::uint32_t[kBest]; // a list in registers: every index below is a constant

__device__ __forceinline__ void order(std::uint32_t& a, std::uint32_t& b) {
    const std::uint32_t larger = max(a, b);
    b                          = min(a, b);
    a                          = larger;
}

// Batcher's odd-even merge sort of eight, descending.
__device__ __forceinline__ void sort(Keys& k) {
    order(k[0], k[1]), order(k[2], k[3]), order(k[4], k[5]), order(k[6], k[7]);
    order(k[0], k[2]), order(k[1], k[3]), order(k[4], k[6]), order(k[5], k[7]);
    order(k[1], k[2]), order(k[5], k[6]);
    order(k[0], k[4]), order(k[1], k[5]), order(k[2], k[6]), order(k[3], k[7]);
    order(k[2], k[4]), order(k[3], k[5]);
    order(k[1], k[2]), order(k[3], k[4]), order(k[5], k[6]);
}

// a: the eight best of two descending lists, descending (the upper half of a bitonic merge).
__device__ __forceinline__ void merge(Keys& a, const Keys& b) {
#pragma unroll
    for (int i = 0; i < kBest; ++i) { a[i] = max(a[i], b[kBest - 1 - i]); }
    order(a[0], a[4]), order(a[1], a[5]), order(a[2], a[6]), order(a[3], a[7]);
    order(a[0], a[2]), order(a[1], a[3]), order(a[4], a[6]), order(a[5], a[7]);
    order(a[0], a[1]), order(a[2], a[3]), order(a[4], a[5]), order(a[6], a[7]);
}

// Lane 0's list becomes the best of the first 2 * Offset lanes' lists.
template <int Offset>
__device__ __forceinline__ void merge_lanes(Keys& k) {
    // NINFERNO-SPECIAL(arch:sm80): the warp maximum is one instruction there (DECISIONS 429).
#if NINFERNO_BUILD_ARCH >= 80
    // The warp's largest key, eight times, and the list that had it moves up. No two keys are equal
    // but the zeros of ended lists: a key holds its row, or its tile and rank. Each turn needs one
    // key less of every list.
    Keys result;
#    pragma unroll
    for (int i = 0; i < kBest; ++i) {
        result[i]       = lanes_max<0xffffffffU>(k[0]);
        const bool take = k[0] == result[i];
#    pragma unroll
        for (int j = 0; j + i + 1 < kBest; ++j) { k[j] = take ? k[j + 1] : k[j]; }
    }
#    pragma unroll
    for (int i = 0; i < kBest; ++i) { k[i] = result[i]; }
#else
    Keys other;
#    pragma unroll
    for (int i = 0; i < kBest; ++i) { other[i] = __shfl_down_sync(0xffffffffu, k[i], Offset); }
    merge(k, other);
    if constexpr (Offset > 1) { merge_lanes<Offset / 2>(k); }
#endif
}

// Thread 0's list becomes the best of the block's lists. All threads call.
__device__ __forceinline__ void merge_block(Keys& k, Keys* warp_lists) {
    merge_lanes<16>(k);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < kBest; ++i) { warp_lists[warp][i] = k[i]; }
    }
    __syncthreads();
    if (warp != 0) { return; }
#pragma unroll
    for (int i = 0; i < kBest; ++i) { k[i] = lane < kWarps ? warp_lists[lane][i] : 0U; }
    merge_lanes<kWarps / 2>(k);
}

// Thread 0: the sum over the block, in a fixed order. All threads call.
__device__ __forceinline__ float sum_block(float value, float* warp_sums) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) { warp_sums[warp] = value; }
    __syncthreads();
    if (threadIdx.x != 0) { return 0.0F; }
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) { sum += warp_sums[i]; }
    return sum;
}

// The choices of a column that its row's sampling weighs anew. Warp 0 calls, lane r < 8 with the
// choice of rank r, its probability, the logarithm of its noise's factor, and what the request's
// penalties and bias add to its logit, `adjusts` where it has any.
__device__ __forceinline__ void write_weighed(int token, float probability, float factor,
                                              bool adjusts, float adjustment, std::int32_t* next,
                                              std::int32_t* tokens, float* probabilities) {
    const int lane    = threadIdx.x;
    const float score = lane < kBest ? logf(probability) + factor + adjustment : -CUDART_INF_F;
    const float best  = warp_max<kBest>(score);
    const float share = lane < kBest ? expf(score - best) : 0.0F;
    float held        = warp_sum<kBest>(probability); // what the eight hold of the whole
    if (adjusts) {
        const float now = warp_sum<kBest>(lane < kBest ? probability * expf(adjustment) : 0.0F);
        held            = now / (max(1.0F - held, 0.0F) + now);
    }
    const float scale = held / warp_sum<kBest>(share);
    int rank          = 0;
#pragma unroll
    for (int i = 0; i < kBest; ++i) {
        const float other = __shfl_sync(kFullWarpMask, score, i);
        rank += other > score || (other == score && i < lane) ? 1 : 0;
    }
    if (lane >= kBest) { return; }
    tokens[rank]        = token;
    probabilities[rank] = share * scale;
    if (rank == 0) { *next = token; }
}

template <bool Single = false>
__global__ __launch_bounds__(kBlock) void draft_choices_kernel(
    const __nv_bfloat16* logits, std::int32_t stride, std::int32_t rows, std::int32_t tiles,
    const std::int32_t* id_map, std::int32_t* next, std::int32_t* tokens, float* probabilities,
    std::int32_t* arrived, TileRecord* records, const SamplingConfig* configs,
    const std::int32_t* positions, std::int32_t offset, float weight, auto columns) {
    __shared__ Keys lists[kWarps];
    __shared__ float sums[kWarps];
    __shared__ Keys winners;
    __shared__ float shared_value;
    __shared__ int last;
    const int tid = threadIdx.x, tile = blockIdx.x, column = blockIdx.y;
    const int first = tid * kRowsPerThread; // the thread's rows in the tile
    const int held  = rows - (tile * kDraftChoiceTile + first);
    const __nv_bfloat16* const x =
        logits + static_cast<std::int64_t>(column) * stride + tile * kDraftChoiceTile + first;
    records += static_cast<std::int64_t>(column) * tiles;

    std::uint32_t bits[kRowsPerThread];
    if (held >= kRowsPerThread && stride % 8 == 0) { // columns start on 16 bytes
        const uint4 a                                 = reinterpret_cast<const uint4*>(x)[0];
        const uint4 b                                 = reinterpret_cast<const uint4*>(x)[1];
        const std::uint32_t words[kRowsPerThread / 2] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < kRowsPerThread; ++i) {
            bits[i] = words[i / 2] >> (16 * (i & 1)) & 0xffffu;
        }
    } else {
#pragma unroll
        for (int i = 0; i < kRowsPerThread; ++i) {
            bits[i] = i < held ? __bfloat16_as_ushort(x[i]) : 0xff80u; // -inf: adds nothing
        }
    }
    int steps;
    if constexpr (std::is_same_v<decltype(columns), CappedColumns>) {
        steps = columns.steps;
        // Match the BF16 boundary of the separate logit_softcap.
#pragma unroll
        for (int i = 0; i < kRowsPerThread; ++i) {
            if (i < held) {
                const float value = __uint_as_float(bits[i] << 16);
                bits[i]           = __bfloat16_as_ushort(
                    __float2bfloat16_rn(columns.cap * tanhf(value * columns.inverse_cap)));
            }
        }
    } else {
        steps = columns;
    }
    Keys best, rest;
#pragma unroll
    for (int i = 0; i < kBest; ++i) {
        best[i] = i < held ? key_of(bits[i], first + i) : 0U;
        rest[i] = i + kBest < held ? key_of(bits[i + kBest], first + i + kBest) : 0U;
    }
    sort(best);
    sort(rest);
    merge(best, rest);
    merge_block(best, lists);
    if (tid == 0) { shared_value = value_of(best[0]); }
    __syncthreads();
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
        const float value = __uint_as_float(bits[i] << 16);
        if (value > -CUDART_INF_F) { sum += expf(value - shared_value); } // no NaN, no -inf
    }
    sum = sum_block(sum, sums);
    __shared__ int row_ids[Single ? 1 : kBlock][kBest + 1];
    if constexpr (Single) {
        // Already ranked across the whole head. No record, fence or ticket.
        if (tid == 0) {
#pragma unroll
            for (int i = 0; i < kBest; ++i) winners[i] = best[i];
            // Retain the existing nonfinite result for an infinite peak.
            shared_value = sum * expf(shared_value - shared_value);
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            TileRecord& record = records[tile];
#pragma unroll
            for (int i = 0; i < kBest; ++i) { record.keys[i] = best[i]; }
            record.sum = sum;
            __threadfence(); // the record, before the arrival that lets another block read it
            last = atomicAdd(arrived + column, 1) + 1 == tiles;
            __threadfence(); // the arrivals, before the records they announce
        }
        __syncthreads();
        if (last == 0) { return; }

        // The column's last block: a thread holds a tile's list, its keys' places now the tile and
        // the rank in it, so that equal values still fall to the lower row. A row's full id
        // survives the merge in shared memory. Only the eight winning ranks need to look it up, all
        // within the final warp.
        Keys tile_keys;
#pragma unroll
        for (int i = 0; i < kBest; ++i) {
            tile_keys[i]    = tid < tiles ? records[tid].keys[i] : 0U;
            row_ids[tid][i] = tid * kDraftChoiceTile + place_of(tile_keys[i]);
            best[i]         = tile_keys[i] == 0
                                  ? 0U
                                  : (tile_keys[i] & 0xffff0000u) |
                                (0xffffu - static_cast<std::uint32_t>(tid * kBest + i));
        }
        const float tile_sum = tid < tiles ? records[tid].sum : 0.0F;
        merge_block(best, lists);
        if (tid == 0) {
#pragma unroll
            for (int i = 0; i < kBest; ++i) { winners[i] = best[i]; }
            arrived[column] = 0;
        }
        __syncthreads();
        const float peak = value_of(winners[0]);
        sum = sum_block(tid < tiles ? tile_sum * expf(value_of(tile_keys[0]) - peak) : 0.0F, sums);
        if (tid == 0) { shared_value = sum; }
        __syncthreads();
    }
    const float peak = value_of(winners[0]);
    if (tid >= kWarpSize) { return; }
    const int row_of        = configs != nullptr ? column / steps : 0; // DraftNoise::steps
    const float temperature = configs != nullptr ? configs[row_of].temperature : 0.0F;
    const bool adjusts      = configs != nullptr && sampling_has_penalties(configs[row_of]);
    const bool weighed      = (temperature > 0.0F || adjusts) && fabsf(peak) < CUDART_INF_F;
    int token               = 0;
    float probability = 0.0F, factor = 0.0F, adjustment = 0.0F;
    if (tid < kBest) {
        const int place   = place_of(winners[tid]);
        const int row     = Single ? place : row_ids[place / kBest][place % kBest];
        token             = id_map != nullptr ? id_map[row] : row;
        const float value = value_of(winners[tid]);
        probability       = expf(value - peak) / shared_value;
        if (!weighed) {
            tokens[column * kBest + tid]        = token;
            probabilities[column * kBest + tid] = probability;
            if (tid == 0) { next[column] = token; }
        }
    }
    if (!weighed) { return; }
    if (tid < kBest) {
        const float value = value_of(winners[tid]);
        if (temperature > 0.0F) {
            factor = -weight * temperature *
                     logf(sampling_noise(configs[row_of].seed,
                                         positions[row_of] + offset + column - row_of * steps,
                                         kSamplePurposeDecode, token));
        }
        if (adjusts) { adjustment = draft_adjustment(value, token, configs[row_of]); }
    }
    write_weighed(token, probability, factor, adjusts, adjustment, next + column,
                  tokens + column * kBest, probabilities + column * kBest);
}

// One thread for the few rows of a round.
__global__ void draft_chain_continue_kernel(const float* probabilities, std::int32_t rows,
                                            std::int32_t done, float floor, float row_floor,
                                            const std::int32_t* caps, const std::int32_t* run_all,
                                            float* held, std::int32_t* extents,
                                            cudaGraphConditionalHandle next) {
    float sum = 0.0F;
    for (std::int32_t row = 0; row < rows; ++row) {
        if (extents[row] <= done) { continue; }
        const float product = probabilities[row * kBest] * (done == 1 ? 1.0F : held[row]);
        held[row]           = product;
        if (product >= row_floor && caps[row] > done) {
            sum += product;
        } else {
            extents[row] = done;
        }
    }
    if (sum > 0.0F && sum >= floor * static_cast<float>(rows)) {
        cudaGraphSetConditional(next, 1);
        return;
    }
    for (std::int32_t row = 0; row < rows; ++row) {
        if (extents[row] > done) { extents[row] = done; }
    }
    if (run_all[0] != 0) { cudaGraphSetConditional(next, 1); }
}

} // namespace

void draft_chain_continue_launch(const Tensor& probabilities, std::int32_t done, float floor,
                                 float row_floor, const Tensor& caps, const Tensor& run_all,
                                 Tensor& held, Tensor& extents, cudaGraphConditionalHandle next,
                                 cudaStream_t stream) {
    draft_chain_continue_kernel<<<1, 1, 0, stream>>>(
        static_cast<const float*>(probabilities.data), probabilities.ne[1], done, floor, row_floor,
        static_cast<const std::int32_t*>(caps.data), static_cast<const std::int32_t*>(run_all.data),
        static_cast<float*>(held.data), static_cast<std::int32_t*>(extents.data), next);
    CUDA_CHECK(cudaGetLastError());
}

void capped_draft_choices_launch(const Tensor& logits, std::int32_t rows,
                                 const std::int32_t* id_map, Tensor& next, DraftChoices& choices,
                                 void* records, float cap, float scale, cudaStream_t stream) {
    const std::int32_t tiles = div_up(rows, kDraftChoiceTile);
    const dim3 grid(static_cast<unsigned int>(tiles), static_cast<unsigned int>(logits.ne[1]));
    draft_choices_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), logits.ne[0], rows, tiles, id_map,
        static_cast<std::int32_t*>(next.data), static_cast<std::int32_t*>(choices.tokens.data),
        static_cast<float*>(choices.probabilities.data),
        static_cast<std::int32_t*>(choices.arrived.data), static_cast<TileRecord*>(records),
        choices.noise.configs, static_cast<const std::int32_t*>(choices.noise.positions.data),
        choices.noise.offset, choices.noise.weight,
        CappedColumns{choices.noise.steps, cap, scale / cap});
    CUDA_CHECK(cudaGetLastError());
}

void draft_choices_launch(const Tensor& logits, std::int32_t rows, const std::int32_t* id_map,
                          Tensor& next, DraftChoices& choices, void* records, cudaStream_t stream) {
    const std::int32_t tiles = div_up(rows, kDraftChoiceTile);
    const dim3 grid(static_cast<unsigned int>(tiles), static_cast<unsigned int>(logits.ne[1]));
    auto launch = [&]<bool Single>() {
        draft_choices_kernel<Single><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), logits.ne[0], rows, tiles, id_map,
            static_cast<std::int32_t*>(next.data), static_cast<std::int32_t*>(choices.tokens.data),
            static_cast<float*>(choices.probabilities.data),
            static_cast<std::int32_t*>(choices.arrived.data), static_cast<TileRecord*>(records),
            choices.noise.configs, static_cast<const std::int32_t*>(choices.noise.positions.data),
            choices.noise.offset, choices.noise.weight, choices.noise.steps);
    };
    if (tiles == 1)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
