#pragma once

// Top sixteen from independent, descending lists of sixteen. A lane owns one
// rank of a list. A zero key is reserved for padding.
#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops::detail::top16 {

// A compact key retains the high half of ordered_score_bits(BF16) and an
// inverse local offset. Expand it with the original row ID. The order transform
// inverts the sixteen trailing zeros of a negative BF16 when promoted to float.
__device__ __forceinline__ std::uint64_t expand(unsigned packed, unsigned row) {
    const auto score = (packed & 0xffff0000U) | ((packed & 0x80000000U) ? 0U : 0xffffU);
    return packed ? (std::uint64_t(score) << 32) | ~row : 0;
}

template <int Step, bool Ascending, class Key>
__device__ __forceinline__ Key compare(Key v, bool reverse = false) {
    const int tid       = threadIdx.x;
    const unsigned mask = 0xffffU << (tid & 16);
    const Key peer      = __shfl_xor_sync(mask, v, Step, 16);
    const bool lower    = ((tid & Step) != 0) ^ Ascending ^ reverse;
    return lower ? (v < peer ? v : peer) : (v > peer ? v : peer);
}

template <bool Ascending = false, class Key>
__device__ __forceinline__ Key finish(Key v) {
    v = compare<8, Ascending>(v);
    v = compare<4, Ascending>(v);
    v = compare<2, Ascending>(v);
    return compare<1, Ascending>(v);
}

template <bool Ascending = false, class Key>
__device__ __forceinline__ Key sort(Key v) {
    const int tid = threadIdx.x;
    v             = compare<1, Ascending>(v, tid & 2);
    v             = compare<2, Ascending>(v, tid & 4);
    v             = compare<1, Ascending>(v, tid & 4);
    v             = compare<4, Ascending>(v, tid & 8);
    v             = compare<2, Ascending>(v, tid & 8);
    v             = compare<1, Ascending>(v, tid & 8);
    return finish<Ascending>(v);
}

// For descending A and ascending B the larger member of each pair forms
// a bitonic list of the sixteen winners. Each level writes a disjoint
// interval, so only one barrier is needed before reading the previous level.
template <int Lists, class Key>
__device__ __forceinline__ Key reduce(Key v, Key* scratch) {
    static_assert(Lists >= 1 && (Lists & (Lists - 1)) == 0);
    const int tid = threadIdx.x;
    if constexpr (Lists > 1) {
        if (tid < Lists * 16) scratch[tid] = v;
        __syncthreads();
        if (tid < Lists * 8) {
            const Key a = scratch[tid];
            const Key b = scratch[Lists * 8 + (tid ^ 15)];
            v           = finish(a > b ? a : b);
        }
        return reduce<Lists / 2>(v, scratch + Lists * 16);
    }
    return v;
}

} // namespace ninferno::ops::detail::top16
