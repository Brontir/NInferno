#pragma once

// The all-layer fold of ReplaySSM: a request's accepted transitions run again over its state from
// the records its verify call left, every GatedDeltaNet layer in one launch.
//
// A CTA has sixteen rows of a value head's state. It asks for them and for its part of every
// accepted column at once, keeps the columns in shared memory and runs the transitions from there:
// a transition that read its own from the records waited for the memory twice.

#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear_attention/gated_delta_net/lanes.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/linear_attention/gated_delta_net/recurrent.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail::gated_delta_net {

// A fold's head counts and conv channels: compile-time for the stacks registered in
// launch_replay_fold, read from FoldAccess at run time for every other one. Constant geometry
// turns the group division and the slot, record and history strides into immediates: A100, 27B
// DFlash2 C4, 846 -> ~700 us a fold (ninfer-all keeps the same split).
template <int QkHeads, int ValueHeads, int ConvChannels>
struct FoldGeometry {
    static constexpr bool kRuntime     = false;
    static constexpr int kQkHeads      = QkHeads;
    static constexpr int kValueHeads   = ValueHeads;
    static constexpr int kConvChannels = ConvChannels;
    static_assert(ValueHeads % QkHeads == 0);
    static_assert(ConvChannels % 128 == 0);
};

struct FoldGeometryRuntime {
    static constexpr bool kRuntime = true;
};

template <class StateT, class Geometry = FoldGeometryRuntime>
struct FoldAccess {
    const __nv_bfloat16* key_record;
    const __nv_bfloat16* value_record;
    const uint2* gate_record;
    const __nv_bfloat16* conv_record;
    StateT* recurrent_layer0;
    __nv_bfloat16* conv_layer0;
    std::int64_t recurrent_layer_stride;
    std::int64_t conv_layer_stride;
    std::int32_t record_capacity;
    std::int32_t width;
    GdnReplayFoldKernelRows rows;
    std::int32_t runtime_qk_heads;
    std::int32_t runtime_value_heads;
    std::int32_t runtime_conv_channels;

    __device__ __forceinline__ std::int32_t qk_heads() const {
        if constexpr (Geometry::kRuntime) {
            return runtime_qk_heads;
        } else {
            return Geometry::kQkHeads;
        }
    }

    __device__ __forceinline__ std::int32_t value_heads() const {
        if constexpr (Geometry::kRuntime) {
            return runtime_value_heads;
        } else {
            return Geometry::kValueHeads;
        }
    }

    __device__ __forceinline__ std::int32_t conv_channels() const {
        if constexpr (Geometry::kRuntime) {
            return runtime_conv_channels;
        } else {
            return Geometry::kConvChannels;
        }
    }

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        const std::int32_t batch       = static_cast<std::int32_t>(blockIdx.y);
        const std::int32_t layer_tile  = static_cast<std::int32_t>(blockIdx.z);
        const int lane                 = threadIdx.x;
        const int warp                 = threadIdx.y;
        const std::int32_t state_tile  = layer_tile & 7;
        const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
        const std::uint32_t group =
            static_cast<std::uint32_t>(value_heads()) / static_cast<std::uint32_t>(qk_heads());
        const std::uint32_t qk_head = value_head / group;
        const std::uint32_t dv_base =
            static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp);
        return {lane,
                warp,
                batch,
                layer_tile >> 3,
                state_tile,
                value_head,
                qk_head,
                dv_base,
                static_cast<std::uint32_t>(lane * kQkPerLane)};
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        return rows.row[coord.batch].commit_columns;
    }

    // Column 0 of the row's records.
    __device__ __forceinline__ std::int64_t first_column(const RecurrentCoordinates& coord) const {
        return (static_cast<std::int64_t>(coord.layer) * record_capacity + coord.batch) * width;
    }

    // The column that recorded transition `token` (GdnReplayFoldRow::last_column).
    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        const GdnReplayFoldKernelRow& row = rows.row[coord.batch];
        const bool beside                 = row.last_column != 0 && token + 1 == row.commit_columns;
        return first_column(coord) + (beside ? row.last_column : token);
    }

    __device__ __forceinline__ const StateT*
    state_read_base(const RecurrentCoordinates& coord) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(value_heads()) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(rows.row[coord.batch].source_state_slot) * slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ StateT* state_write_base(const RecurrentCoordinates& coord) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(value_heads()) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(rows.row[coord.batch].destination_state_slot) *
                   slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return key_record + (column(coord, token) * qk_heads() + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return value_record + (column(coord, token) * value_heads() + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_record_gate(gate_record,
                                column(coord, token) * value_heads() + coord.value_head);
    }

    __device__ __forceinline__ void publish_final_conv_history(const RecurrentCoordinates& coord,
                                                               std::int32_t commit) const {
        const std::int32_t channels = conv_channels();
        const std::int32_t tile_block =
            static_cast<std::int32_t>(coord.value_head) * 8 + coord.state_tile;
        if (tile_block >= channels / 128) { return; }

        const std::int32_t tid     = coord.warp * kWarpSize + coord.lane;
        const std::int32_t channel = tile_block * 128 + tid;
        const __nv_bfloat16* source_history =
            conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride +
            static_cast<std::int64_t>(rows.row[coord.batch].source_state_slot) * (3LL * channels) +
            channel;
        __nv_bfloat16* destination_history =
            conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride +
            static_cast<std::int64_t>(rows.row[coord.batch].destination_state_slot) *
                (3LL * channels) +
            channel;
        const __nv_bfloat16* record = conv_record + first_column(coord) * channels + channel;

        __nv_bfloat16 h0;
        __nv_bfloat16 h1;
        const __nv_bfloat16 h2 = conv_record[column(coord, commit - 1) * channels + channel];
        if (commit == 1) {
            h0 = source_history[channels];
            h1 = source_history[2LL * channels];
        } else if (commit == 2) {
            h0 = source_history[2LL * channels];
            h1 = record[0];
        } else {
            h0 = record[static_cast<std::int64_t>(commit - 3) * channels];
            h1 = record[static_cast<std::int64_t>(commit - 2) * channels];
        }
        destination_history[0]              = h0;
        destination_history[channels]       = h1;
        destination_history[2LL * channels] = h2;
    }
};

// Shared memory of a CTA, bytes a transition: its key as the lanes read it, four scalars (alpha,
// beta, the key's inverse norm), a value for each of the CTA's rows.
inline constexpr int kFoldStageBytes = 2 * kStateDim + 16 + 2 * kBlockDv;

struct FoldStage {
    char* at;

    __device__ __forceinline__ __nv_bfloat16* key(int token) const {
        return reinterpret_cast<__nv_bfloat16*>(at + token * kFoldStageBytes);
    }

    __device__ __forceinline__ float* gate(int token) const {
        return reinterpret_cast<float*>(at + token * kFoldStageBytes + 2 * kStateDim);
    }

    __device__ __forceinline__ __nv_bfloat16* values(int token) const {
        return reinterpret_cast<__nv_bfloat16*>(at + token * kFoldStageBytes + 2 * kStateDim + 16);
    }
};

template <class StateT, class Geometry>
__device__ __forceinline__ void stage_transitions(const FoldStage& stage,
                                                  const FoldAccess<StateT, Geometry>& access,
                                                  const RecurrentCoordinates& coord, int count) {
    constexpr int kThreads = kWarpSize * kNumWarps, kAtOnce = 4;
    const int tid = coord.warp * kWarpSize + coord.lane;
    for (int i = tid; i < 2 * count; i += kThreads) { // eight values
        const int token = i >> 1, first = 8 * (i & 1);
        store_vec(
            stage.values(token) + first,
            load_vec<uint4>(access.value_ptr(coord, token) + coord.state_tile * kBlockDv + first));
    }
    if (tid < count) {
        const RawGatePair gate = access.load_gate(coord, tid);
        stage.gate(tid)[0]     = expf(gate.g);
        stage.gate(tid)[1]     = gate.beta;
    }
    for (int first = coord.warp; first < count; first += kAtOnce * kNumWarps) { // a key a warp
        uint2 bits[kAtOnce];
        float squares[kAtOnce];
#pragma unroll
        for (int i = 0; i < kAtOnce; ++i) {
            const int token = first + i * kNumWarps;
            bits[i]         = make_uint2(0, 0);
            if (token < count) {
                bits[i] = load_vec<uint2>(access.key_ptr(coord, token) + coord.dqk_base);
            }
        }
#pragma unroll
        for (int i = 0; i < kAtOnce; ++i) {
            const Float4 k = floats_of(bits[i]);
            squares[i]     = 0.0f;
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { squares[i] += k.at[c] * k.at[c]; }
        }
        warp_sum_all(squares);
#pragma unroll
        for (int i = 0; i < kAtOnce; ++i) {
            const int token = first + i * kNumWarps;
            if (token >= count) { break; }
            store_vec(stage.key(token) + lane_place(coord.lane), bits[i]);
            if (coord.lane == 0) { stage.gate(token)[2] = rsqrtf(squares[i] + kQkL2NormEps); }
        }
    }
}

// Sums two values over the 16 lanes of a row pair in the order of warp_sum_all, whose first step a
// lane has made, and leaves value i with lanes 8 i ... 8 i + 7 of the 16.
__device__ __forceinline__ float fold_sum(const float (&value)[kLaneRows], int lane) {
    const bool second = lane & 8;
    float one         = (second ? value[1] : value[0]) +
                __shfl_xor_sync(kFullWarpMask, second ? value[0] : value[1], 8);
    one += __shfl_xor_sync(kFullWarpMask, one, 4);
    one += __shfl_xor_sync(kFullWarpMask, one, 2);
    one += __shfl_xor_sync(kFullWarpMask, one, 1);
    return one;
}

// With a common short extent, each warp can issue the complete record
// before applying any transition. Each state row still rounds only once.
template <class StateT, class Geometry, int T>
__global__ void __launch_bounds__(kWarpSize* kNumWarps)
    recurrent_short_fold_kernel(const __grid_constant__ FoldAccess<StateT, Geometry> access) {
    static_assert(T == 1 || T == 2);
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    const auto destination = access.state_write_base(coord);
    RawQkLane keys[T];
    RawGatePair gates[T];
    Bf16x4Pack values[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        keys[t]   = load_raw_qk_lane(access.key_ptr(coord, t), coord.dqk_base);
        values[t] = load_vec<Bf16x4Pack>(access.value_ptr(coord, t) + coord.dv_base);
        gates[t]  = access.load_gate(coord, t);
    }
    access.publish_final_conv_history(coord, T);
#pragma unroll
    for (int t = 0; t < T; t++) {
        apply_gdn_transition<true>(state, keys[t].value, values[t], gates[t].g, gates[t].beta);
    }
    store_state_tile(state, destination, coord);
}

// Shared memory: the most accepted columns of a row times kFoldStageBytes.
template <class StateT, class Geometry>
__global__ void __launch_bounds__(kWarpSize* kNumWarps)
    recurrent_fold_kernel(const __grid_constant__ FoldAccess<StateT, Geometry> access) {
    const RecurrentCoordinates coord = access.coordinates();
    const int count                  = access.active_columns(coord);
    if (count == 0) { return; }
    extern __shared__ __align__(16) char smem[];
    const FoldStage stage{smem};
    const int lane = coord.lane, row = static_cast<int>(coord.dv_base);
    LaneState state;
    load_lanes(state, access.state_read_base(coord), row, lane);
    stage_transitions(stage, access, coord, count);
    __syncthreads();
    // The lane's row of the CTA's values: the one whose sum it holds.
    const int own = coord.warp * kDvPerWarp + (lane >> 4) * 2 + ((lane >> 3) & 1);
    for (int token = 0; token < count; ++token) {
        LaneVector key;
        float sums[kLaneRows];
        load_lane_vector(key, stage.key(token), lane);
        lane_products(state, key, sums);
        const float sum = fold_sum(sums, lane);
        lane_transition(state, state, key, load_vec<float4>(stage.gate(token)), sum,
                        __bfloat162float(stage.values(token)[own]), lane, 0, 8);
    }
    store_lanes(state, access.state_write_base(coord), row, lane);
    // Not while the states are read: writes among the reads cost an RTX 2080 Ti 1 to 2 % of the
    // step.
    access.publish_final_conv_history(coord, count);
}

} // namespace ninferno::ops::detail::gated_delta_net
