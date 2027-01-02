#pragma once

// A tile of a value head's state over a warp's lanes, for the kernels that run several transitions
// in turn (mixer.cuh, fold.cuh): a lane holds two rows by eight columns, lanes j and j + 16 the
// same columns, 4 j on and 64 + 4 j on, of the warp's first and last two rows. So of the 32 terms
// of a row's product that recurrent.cuh's warp_sum_all adds, a lane makes the first step alone; the
// rest of the sums, in the same order, take a third of the shuffles.

#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear_attention/gated_delta_net/recurrent.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail::gated_delta_net {

inline constexpr int kLaneRows    = kDvPerWarp / 2; // of the state in a lane
inline constexpr int kLaneColumns = 2 * kQkPerLane; // and columns: two parts of kQkPerLane

using LaneState  = float[kLaneRows][kLaneColumns];
using LaneVector = float[kLaneColumns];

struct Float4 {
    float at[4];
};

__device__ __forceinline__ Float4 floats_of(uint2 bits) {
    const float2 lo = bf16x2_bits_to_float2(bits.x), hi = bf16x2_bits_to_float2(bits.y);
    return {{lo.x, lo.y, hi.x, hi.y}};
}

// The warp's four rows of a head's state from `row` on.
template <class StateT>
__device__ __forceinline__ void load_lanes(LaneState& state, const StateT* head, int row,
                                           int lane) {
    const StateT* rows = head + static_cast<std::int64_t>(row + (lane >> 4) * 2) * kStateDim +
                         (lane & 15) * kQkPerLane;
#pragma unroll
    for (int r = 0; r < kLaneRows; ++r) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            float four[kQkPerLane];
            load_qk_lane(four, rows + r * kStateDim, part * (kStateDim / 2));
#pragma unroll
            for (int k = 0; k < kQkPerLane; ++k) { state[r][part * kQkPerLane + k] = four[k]; }
        }
    }
}

template <class StateT>
__device__ __forceinline__ void store_lanes(const LaneState& state, StateT* head, int row,
                                            int lane) {
    StateT* rows = head + static_cast<std::int64_t>(row + (lane >> 4) * 2) * kStateDim +
                   (lane & 15) * kQkPerLane;
#pragma unroll
    for (int r = 0; r < kLaneRows; ++r) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            float four[kQkPerLane];
#pragma unroll
            for (int k = 0; k < kQkPerLane; ++k) { four[k] = state[r][part * kQkPerLane + k]; }
            store_qk_lane(four, rows + r * kStateDim, part * (kStateDim / 2));
        }
    }
}

// Where the four values of lane `lane` of a key or a query stand in the order the lanes read.
__device__ __forceinline__ int lane_place(int lane) {
    return (lane & 15) * kLaneColumns + (lane >> 4) * kQkPerLane;
}

// A lane's columns of a vector in that order.
__device__ __forceinline__ void load_lane_vector(LaneVector& out, const __nv_bfloat16* vector,
                                                 int lane) {
    const uint4 bits = load_vec<uint4>(vector + (lane & 15) * kLaneColumns);
    const Float4 lo  = floats_of(make_uint2(bits.x, bits.y)),
                 hi  = floats_of(make_uint2(bits.z, bits.w));
#pragma unroll
    for (int k = 0; k < kQkPerLane; ++k) { out[k] = lo.at[k], out[kQkPerLane + k] = hi.at[k]; }
}

// A lane's rows of the state times its columns of a vector.
__device__ __forceinline__ void lane_products(const LaneState& state, const LaneVector& vector,
                                              float* out) {
#pragma unroll
    for (int r = 0; r < kLaneRows; ++r) {
        float part[2] = {0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kLaneColumns; ++k) { part[k / kQkPerLane] += state[r][k] * vector[k]; }
        out[r] = part[0] + part[1];
    }
}

// `to`: `from` past a transition, in the arithmetic of apply_gdn_transition<true>. `gate`: alpha,
// beta and the key's inverse norm. A lane may hold a row's sum with the raw key and the row's
// value: for row r of the lane, lane `holder + apart * r` of the 16 does.
__device__ __forceinline__ void lane_transition(LaneState& to, const LaneState& from,
                                                const LaneVector& key, float4 gate, float sum,
                                                float value, int lane, int holder, int apart) {
    const float delta = gate.y * (value - gate.x * (sum * gate.z));
    const float own   = delta * gate.z;
#pragma unroll
    for (int r = 0; r < kLaneRows; ++r) {
        const float by = __shfl_sync(kFullWarpMask, own, (lane & 16) + holder + apart * r);
#pragma unroll
        for (int k = 0; k < kLaneColumns; ++k) { to[r][k] = gate.x * from[r][k] + by * key[k]; }
    }
}

// Sums four values over the 16 lanes of a row pair in the order of warp_sum_all, whose first step
// a lane has made, and leaves value i with lanes 4 i ... 4 i + 3 of the 16.
__device__ __forceinline__ float mix_sum(const float (&value)[4], int lane) {
    const bool half = lane & 8, quarter = lane & 4;
    float two[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        two[i] = (half ? value[2 + i] : value[i]) +
                 __shfl_xor_sync(kFullWarpMask, half ? value[i] : value[2 + i], 8);
    }
    float one =
        (quarter ? two[1] : two[0]) + __shfl_xor_sync(kFullWarpMask, quarter ? two[0] : two[1], 4);
    one += __shfl_xor_sync(kFullWarpMask, one, 2);
    one += __shfl_xor_sync(kFullWarpMask, one, 1);
    return one;
}

} // namespace ninferno::ops::detail::gated_delta_net
