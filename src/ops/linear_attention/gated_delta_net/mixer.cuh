#pragma once

// A Gated DeltaNet's verify call past its input projection in one launch: the causal convolution of
// the projected rows, the recurrence over them and the gated norm of its output. A column's bytes
// are those of causal_conv1d_silu, gated_delta_net (a transition a token) and gated_rmsnorm over
// its text.
//
// The grid's first CTAs convolve the queries and keys, a vector a warp, and count themselves in a
// ticket. The others each hold some rows of a value head's state: they load them, convolve their
// own value rows, wait for the queries and keys and run the tokens. The last of a head's to end
// norms the head's output. So the state's read, the longest part of the call, hides the
// convolution, and nothing is launched between the parts.

#include "core/pdl.cuh"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/linear_attention/gated_delta_net/mixer.h"
#include "ops/linear_attention/gated_delta_net/recurrent.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail::gated_delta_net {

namespace mixer {

static_assert(kVector == kStateDim && kWarps * kDvPerWarp == kRows && kThreads == 32 * kWarps);

inline constexpr int kLaneRows    = kDvPerWarp / 2; // of the state in a lane
inline constexpr int kLaneColumns = 2 * kQkPerLane; // and columns: two parts of kQkPerLane

} // namespace mixer

template <class StateT>
struct MixCall {
    const __nv_bfloat16* projected;   // [channels, T, B]: the q, k and v rows, the call's record
    const __nv_bfloat16* conv_weight; // [channels, 4]
    const __nv_bfloat16* conv_states; // [channels, 3, slots]
    const float* g;                   // [Hv, T, B]
    const float* beta;
    const StateT* states;              // [128, 128, Hv, slots]
    const std::int32_t* valid_columns; // [B], or null: T of every row
    const std::int32_t* initial_slots; // [B]
    // The side columns of a call that has some (GdnSideColumns), [T, B] and [B].
    const std::int32_t* places;
    const std::int32_t* chain_columns;
    __nv_bfloat16* key_record;         // [128, Hq, T, B]
    __nv_bfloat16* value_record;       // [128, Hv, T, B]
    uint2* gate_record;                // [Hv, T, B]
    const __nv_bfloat162* norm_weight; // [128]
    const __nv_bfloat162* gate;        // [128, Hv, T, B]
    // The call's own memory: the queries and keys in the order the recurrence's lanes read them
    // ([128, T, Hq, B] each), their inverse norms ([2, T, Hq, B]) and the recurrence's output.
    __nv_bfloat16* vectors[2];
    float* inverses;
    __nv_bfloat16* recurrent; // [128, Hv, T, B]
    __nv_bfloat162* out;      // [128, Hv, T, B]
    // Zero between calls: the CTAs done with their part of the grid, and each head's.
    unsigned* ticket;
    unsigned* arrivals; // [Hv, B]
    head_map heads;
    std::int32_t width;
    std::int32_t batches;
    std::int32_t groups; // over 0: `out` in the tiled order of a head group's heads
    float scale;
    float eps;

    __device__ __forceinline__ std::int32_t qk_rows() const { return heads.H_qk * kStateDim; }

    __device__ __forceinline__ std::int32_t channels() const {
        return 2 * qk_rows() + heads.H_v * kStateDim;
    }

    __device__ __forceinline__ int valid(int batch) const {
        return valid_columns == nullptr ? width : valid_columns[batch];
    }

    // The column before `token` in its text. A sequence's chain comes first; a column past its
    // valid ones has no place.
    template <bool Sides>
    __device__ __forceinline__ int parent(int batch, int token) const {
        if constexpr (Sides) {
            const std::int32_t* row = places + static_cast<std::int64_t>(batch) * width;
            if (token >= chain_columns[batch] && token < valid_columns[batch]) {
                return row[token] - row[0] - 1;
            }
        }
        return token - 1;
    }

    // Counts the CTA, called by all of its threads: who sees the count sees what they stored. The
    // grid's last CTA turns the ticket back to zero.
    __device__ __forceinline__ void count() const {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) { atomicInc(ticket, gridDim.x - 1); }
    }

    // Relaxed, not weak: ptxas takes weak memory for unchanged within a kernel and drops the loop
    // that waits for it.
    __device__ __forceinline__ int counted() const {
        unsigned done;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(done) : "l"(ticket));
        return static_cast<int>(done);
    }
};

struct Float4 {
    float at[4];
};

__device__ __forceinline__ Float4 floats_of(uint2 bits) {
    const float2 lo = bf16x2_bits_to_float2(bits.x), hi = bf16x2_bits_to_float2(bits.y);
    return {{lo.x, lo.y, hi.x, hi.y}};
}

__device__ __forceinline__ unsigned bf16x2_bits(float a, float b) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    return load_vec<unsigned>(&pair);
}

// The causal convolution of four neighbouring channels at one token, oldest tap first. The call's
// own rows leave before the sequence's slot is known, its history after.
template <bool Sides, class StateT>
__device__ __forceinline__ uint2 mix_convolve(const MixCall<StateT>& c, int batch, int channel,
                                              int token, const std::int32_t& slot) {
    const std::int64_t channels = c.channels();
    const __nv_bfloat16* tokens =
        c.projected + static_cast<std::int64_t>(batch) * c.width * channels + channel;
    const int parent = c.template parent<Sides>(batch, token);
    uint2 row[4], weight[4];
#pragma unroll
    for (int i = 3; i >= 0; --i) {
        const int at = i == 3 ? token : parent + i - 2;
        weight[i]    = load_vec<uint2>(c.conv_weight + i * channels + channel);
        row[i]       = make_uint2(0, 0);
        if (at >= 0) { row[i] = load_vec<uint2>(tokens + at * channels); }
    }
    if (parent < 2) {
        const __nv_bfloat16* history = c.conv_states + (3LL * slot + 3) * channels + channel;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int at = parent + i - 2;
            if (at < 0) { row[i] = load_vec<uint2>(history + at * channels); }
        }
    }
    float conv[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const Float4 w = floats_of(weight[i]), x = floats_of(row[i]);
#pragma unroll
        for (int r = 0; r < 4; ++r) { conv[r] = fmaf(w.at[r], x.at[r], conv[r]); }
    }
    return make_uint2(bf16x2_bits(silu(conv[0]), silu(conv[1])),
                      bf16x2_bits(silu(conv[2]), silu(conv[3])));
}

// A convolving CTA: a warp makes the query or the key of a head at a token, in the lanes' order,
// and its inverse norm.
template <bool Sides, class StateT>
__device__ __forceinline__ void mix_vectors(const MixCall<StateT>& c, int index) {
    const int lane = threadIdx.x & 31, vector = index * mixer::kWarps + (threadIdx.x >> 5);
    const int kind = vector & 1, token = (vector >> 1) % c.width,
              row = (vector >> 1) / c.width; // a head of a sequence
    if (row < c.heads.H_qk * c.batches) {
        const int batch = row / c.heads.H_qk, head = row - batch * c.heads.H_qk;
        const std::int32_t slot = c.initial_slots[batch], valid = c.valid(batch);
        const int channel = (kind * c.heads.H_qk + head) * kStateDim + 4 * lane;
        const uint2 bits  = mix_convolve<Sides>(c, batch, channel, token, slot);
        if (token < valid) {
            const Float4 v = floats_of(bits);
            float squares  = 0.0f;
#pragma unroll
            for (int k = 0; k < kQkPerLane; ++k) { squares += v.at[k] * v.at[k]; }
            const float inverse = rsqrtf(warp_sum(squares) + kQkL2NormEps);
            // Lane j of a row takes parts j and j + 16.
            store_vec(c.vectors[kind] + static_cast<std::int64_t>(vector >> 1) * kStateDim +
                          (lane & 15) * mixer::kLaneColumns + (lane >> 4) * kQkPerLane,
                      bits);
            if (lane == 0) { c.inverses[vector] = kind == 0 ? inverse * c.scale : inverse; }
            if (kind == 1) {
                const std::int64_t column = static_cast<std::int64_t>(batch) * c.width + token;
                store_vec(c.key_record + (column * c.heads.H_qk + head) * kStateDim + 4 * lane,
                          bits);
            }
        }
    }
    c.count();
}

// What a CTA of the recurrence shares, by token (mixer::kStageBytes).
struct MixStage {
    static constexpr int bytes = mixer::kStageBytes;
    char* at;

    __device__ __forceinline__ __nv_bfloat16* vector(int token, int kind) const {
        return reinterpret_cast<__nv_bfloat16*>(at + token * bytes) + kind * kStateDim;
    }

    __device__ __forceinline__ float* scalars(int token) const { // alpha, beta, 1/|k|, scale/|q|
        return reinterpret_cast<float*>(at + token * bytes + 4 * kStateDim);
    }

    __device__ __forceinline__ __nv_bfloat16* values(int token) const {
        return reinterpret_cast<__nv_bfloat16*>(at + token * bytes + 4 * kStateDim + 16);
    }
};

struct MixTile {
    int batch, head, qk_head, rows, slot, valid; // rows: the first of the CTA's
    std::int64_t column;                         // the sequence's first token of the call's
};

// The CTA's value rows and the gates: 32 tokens at a time, one a lane, and a warp its four rows.
template <bool Sides, class StateT>
__device__ __forceinline__ void mix_values(const MixStage& stage, const MixCall<StateT>& c,
                                           const MixTile& t) {
    const int warp = threadIdx.x >> 5, row = t.rows + warp * kDvPerWarp;
    for (int token = threadIdx.x & 31; token < t.valid; token += kWarpSize) {
        const std::int64_t head = (t.column + token) * c.heads.H_v + t.head;
        if (warp == 0) {
            const RawGatePair gate  = load_source_gate(c.g, c.beta, head);
            stage.scalars(token)[0] = expf(gate.g);
            stage.scalars(token)[1] = gate.beta;
            if (t.rows == 0) { c.gate_record[head] = gate.bits; }
        }
        const uint2 bits = mix_convolve<Sides>(
            c, t.batch, 2 * c.qk_rows() + t.head * kStateDim + row, token, t.slot);
        store_vec(stage.values(token) + warp * kDvPerWarp, bits);
        store_vec(c.value_record + head * kStateDim + row, bits);
    }
}

// The queries and keys of the CTA's head, once the grid's first CTAs have made them all.
template <class StateT>
__device__ __forceinline__ void mix_fetch(const MixStage& stage, const MixCall<StateT>& c,
                                          const MixTile& t, int convolvers) {
    constexpr int kChunks = kStateDim / 8; // of 16 bytes, a vector
    const std::int64_t first =
        (static_cast<std::int64_t>(t.batch) * c.heads.H_qk + t.qk_head) * c.width;
    const int tid = threadIdx.x;
    if (tid == 0) {
        while (c.counted() < convolvers) {}
    }
    __syncthreads();
    for (int i = tid; i < 2 * t.valid * kChunks; i += mixer::kThreads) {
        const int token = i / (2 * kChunks), kind = i / kChunks & 1, chunk = i % kChunks;
        store_vec(stage.vector(token, kind) + chunk * 8,
                  load_vec<uint4>(c.vectors[kind] + (first + token) * kStateDim + chunk * 8));
    }
    if (tid < 2 * t.valid) { stage.scalars(tid >> 1)[3 - (tid & 1)] = c.inverses[2 * first + tid]; }
    // Every CTA has its turn in the ticket, this one with nothing to publish.
    if (tid == 0) { atomicInc(c.ticket, gridDim.x - 1); }
    __syncthreads();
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

using LaneState  = float[mixer::kLaneRows][mixer::kLaneColumns];
using LaneVector = float[mixer::kLaneColumns];

// A lane's rows of the state times its columns of a vector.
__device__ __forceinline__ void mix_products(const LaneState& state, const LaneVector& vector,
                                             float* out) {
#pragma unroll
    for (int r = 0; r < mixer::kLaneRows; ++r) {
        float part[2] = {0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < mixer::kLaneColumns; ++k) {
            part[k / kQkPerLane] += state[r][k] * vector[k];
        }
        out[r] = part[0] + part[1];
    }
}

// The recurrence over the staged tokens, in recurrent.cuh's arithmetic. A token's output and the
// next token's product read the same state, so one reduction gives both.
template <bool Sides, class StateT>
struct MixRecurrence {
    const MixCall<StateT>& c;
    const MixStage& stage;
    const MixTile& t;
    const int lane, row; // its lane and its row of the output

    __device__ __forceinline__ void load(LaneVector& out, int token, int kind) const {
        const uint4 bits =
            load_vec<uint4>(stage.vector(token, kind) + (lane & 15) * mixer::kLaneColumns);
        const Float4 lo = floats_of(make_uint2(bits.x, bits.y)),
                     hi = floats_of(make_uint2(bits.z, bits.w));
#pragma unroll
        for (int k = 0; k < kQkPerLane; ++k) { out[k] = lo.at[k], out[kQkPerLane + k] = hi.at[k]; }
    }

    // `to`: `from` past the transition of `token`, whose product with its key `mine` holds.
    __device__ __forceinline__ void step(LaneState& to, const LaneState& from,
                                         const LaneVector& key, int token, float mine) const {
        const float4 s    = load_vec<float4>(stage.scalars(token));
        const float v     = __bfloat162float(stage.values(token)[row - t.rows]);
        const float delta = s.y * (v - s.x * (mine * s.z));
        const float own   = delta * s.z;
#pragma unroll
        for (int r = 0; r < mixer::kLaneRows; ++r) {
            const float by = __shfl_sync(kFullWarpMask, own, (lane & 16) + 8 + 4 * r);
#pragma unroll
            for (int k = 0; k < mixer::kLaneColumns; ++k) {
                to[r][k] = s.x * from[r][k] + by * key[k];
            }
        }
    }

    __device__ __forceinline__ void publish(int token, float mine) const {
        if ((lane & 11) == 0) {
            c.recurrent[((t.column + token) * c.heads.H_v + t.head) * kStateDim + row] =
                __float2bfloat16(mine * stage.scalars(token)[3]);
        }
    }

    // The columns beside the chain that start from the state after `parent`.
    __device__ __forceinline__ void sides(const LaneState& state, int chain, int parent) const {
        for (int side = chain; side < t.valid; ++side) {
            if (c.template parent<true>(t.batch, side) != parent) { continue; }
            LaneVector vector;
            LaneState own;
            float sums[4]{};
            load(vector, side, 1);
            mix_products(state, vector, sums + 2);
            step(own, state, vector, side, mix_sum(sums, lane));
            load(vector, side, 0);
            mix_products(own, vector, sums);
            publish(side, mix_sum(sums, lane));
        }
    }

    __device__ __forceinline__ void run(LaneState& state) const {
        const int chain = Sides ? c.chain_columns[t.batch] : t.valid;
        LaneVector key, query;
        float sums[4]{};
        load(key, 0, 1);
        mix_products(state, key, sums + 2);
        float mine = mix_sum(sums, lane);
        for (int token = 0; token < chain; ++token) {
            step(state, state, key, token, mine);
            load(query, token, 0);
            mix_products(state, query, sums);
            if (token + 1 < chain) {
                load(key, token + 1, 1);
                mix_products(state, key, sums + 2);
            }
            mine = mix_sum(sums, lane);
            publish(token, mine);
            if constexpr (Sides) { sides(state, chain, token); }
        }
    }
};

// The gated norm of a head's rows at the tokens from `begin` on, a token a warp, in
// rmsnorm_warp_bf16x2_kernel's order of sums. A warp's tokens are read at once.
template <RmsEpilogue Gate, class StateT>
__device__ __forceinline__ void mix_norm(const MixCall<StateT>& c, const MixTile& t, int begin) {
    constexpr int kPairs = kStateDim / 2, kPairsPerLane = kPairs / kWarpSize,
                  kTokens = mixer::kNormTokens;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int out_head = t.head;
    if (c.groups > 0) {
        const int per = c.heads.H_v / c.groups;
        out_head      = (t.head % per) * c.groups + t.head / per;
    }
    float2 weights[kPairsPerLane];
    std::uint32_t values[kTokens][kPairsPerLane], gates[kTokens][kPairsPerLane];
#pragma unroll
    for (int k = 0; k < kPairsPerLane; ++k) {
        weights[k] = __bfloat1622float2(c.norm_weight[lane + k * kWarpSize]);
    }
#pragma unroll
    for (int i = 0; i < kTokens; ++i) {
        const int token          = begin + warp + i * mixer::kWarps;
        const std::int64_t first = ((t.column + token) * c.heads.H_v + t.head) * kPairs + lane;
#pragma unroll
        for (int k = 0; k < kPairsPerLane; ++k) {
            values[i][k] = gates[i][k] = 0;
            if (token < c.width) {
                gates[i][k] = load_vec<std::uint32_t>(c.gate + first + k * kWarpSize);
            }
            if (token < t.valid) { // other CTAs of the grid have just written it
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                             : "=r"(values[i][k])
                             : "l"(reinterpret_cast<const __nv_bfloat162*>(c.recurrent) + first +
                                   k * kWarpSize)
                             : "memory");
            }
        }
    }
    float sums[kTokens];
#pragma unroll
    for (int i = 0; i < kTokens; ++i) {
        sums[i] = 0.0f;
#pragma unroll
        for (int k = 0; k < kPairsPerLane; ++k) {
            const float2 x = bf16x2_bits_to_float2(values[i][k]);
            sums[i] += x.x * x.x + x.y * x.y;
        }
    }
    warp_sum_all(sums);
#pragma unroll
    for (int i = 0; i < kTokens; ++i) {
        const int token = begin + warp + i * mixer::kWarps;
        if (token >= c.width) { break; }
        const float inv    = rsqrtf(sums[i] / static_cast<float>(kStateDim) + c.eps);
        __nv_bfloat162* to = c.out + ((t.column + token) * c.heads.H_v + out_head) * kPairs + lane;
#pragma unroll
        for (int k = 0; k < kPairsPerLane; ++k) {
            const float2 x = bf16x2_bits_to_float2(values[i][k]),
                         z = bf16x2_bits_to_float2(gates[i][k]);
            to[k * kWarpSize] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Gate>(x.x, inv, weights[k].x, z.x),
                                      rmsnorm_epilogue<Gate>(x.y, inv, weights[k].y, z.y));
        }
    }
}

// Grid: mixer::convolvers CTAs, then mixer::kTiles a value head and sequence; shared memory
// width * mixer::kStageBytes. Sides: a call with side columns, which cost the others registers.
template <RmsEpilogue Gate, bool Sides, class StateT>
__global__ void __launch_bounds__(mixer::kThreads)
    gdn_mix_record_kernel(const __grid_constant__ MixCall<StateT> c) {
    const int convolvers = mixer::convolvers(c.heads.H_qk, c.width, c.batches);
    const int index      = static_cast<int>(blockIdx.x) - convolvers;
    if (index < 0) {
        pdl::wait_for_dependencies();
        mix_vectors<Sides>(c, blockIdx.x);
        return;
    }
    extern __shared__ char smem[];
    const MixStage stage{smem};
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    MixTile t;
    t.rows    = index % mixer::kTiles * mixer::kRows;
    t.batch   = index / mixer::kTiles / c.heads.H_v;
    t.head    = index / mixer::kTiles - t.batch * c.heads.H_v;
    t.qk_head = c.heads.qk_head(t.head);
    t.column  = static_cast<std::int64_t>(t.batch) * c.width;
    t.valid   = c.valid(t.batch);
    t.slot    = c.initial_slots[t.batch];
    // The state is the last fold's: its loads go out before the wait.
    LaneState state;
    const int row0     = t.rows + warp * kDvPerWarp; // the warp's four
    const StateT* rows = c.states +
                         ((static_cast<std::int64_t>(t.slot) * c.heads.H_v + t.head) * kStateDim +
                          row0 + (lane >> 4) * 2) *
                             kStateDim +
                         (lane & 15) * kQkPerLane;
#pragma unroll
    for (int r = 0; r < mixer::kLaneRows; ++r) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            float four[kQkPerLane];
            load_qk_lane(four, rows + r * kStateDim, part * (kStateDim / 2));
#pragma unroll
            for (int k = 0; k < kQkPerLane; ++k) { state[r][part * kQkPerLane + k] = four[k]; }
        }
    }
    pdl::wait_for_dependencies();
    mix_values<Sides>(stage, c, t);
    mix_fetch(stage, c, t, convolvers);
    MixRecurrence<Sides, StateT>{c, stage, t, lane, row0 + (lane >> 4) * 2 + ((lane >> 2) & 1)}.run(
        state);
    __threadfence();
    __syncthreads();
    auto* last = reinterpret_cast<int*>(smem);
    if (threadIdx.x == 0) {
        unsigned* arrivals = c.arrivals + t.batch * c.heads.H_v + t.head;
        *last              = atomicInc(arrivals, mixer::kTiles - 1) == mixer::kTiles - 1;
    }
    __syncthreads();
    if (*last) {
        for (int token = 0; token < c.width; token += mixer::kNormTokens * mixer::kWarps) {
            mix_norm<Gate>(c, t, token);
        }
    }
}

} // namespace ninferno::ops::detail::gated_delta_net
