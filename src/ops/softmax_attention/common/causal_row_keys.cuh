#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops::detail {

// The keys a query row sees: those to its own column's, `own` (-1: a row of no column). With Sides,
// of a column beside the chain of its row (causal_softmax_attention's `places`): those before its
// place in the text, and its own.
template <bool Sides>
struct CausalRowKeys {
    int own, place;

    __device__ __forceinline__ CausalRowKeys(int own_key, const std::int32_t* places, int token)
        : own(own_key), place(0) {
        if constexpr (Sides) place = own_key < 0 ? 0 : places[token];
    }

    __device__ __forceinline__ bool operator()(int key) const {
        if constexpr (Sides) return key < place || key == own;
        return key <= own;
    }
};

} // namespace ninferno::ops::detail
