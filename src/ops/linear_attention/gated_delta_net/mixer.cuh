#pragma once

// A Gated DeltaNet's verify call past its input projection in one launch: the causal convolution of
// the projected rows, the recurrence over them and the gated norm of its output. A column's bytes
// are those of causal_conv1d_silu, gated_delta_net (a transition a token) and gated_rmsnorm over
// its text.
//
// The grid's first CTAs convolve the queries and keys a vector a warp. They increment a
// ticket or one of the head counters. The others each hold some rows of a value head's state: they
// load them, convolve their own value rows, wait for the queries and keys and run the tokens. The
// last of a head's to end norms the head's output. So the state's read, the longest part of the
// call, hides the convolution, and nothing is launched between the parts.

#include "core/pdl.cuh"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/linear_attention/gated_delta_net/fold.cuh"
#include "ops/linear_attention/gated_delta_net/lanes.cuh"
#include "ops/linear_attention/gated_delta_net/mixer.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail::gated_delta_net {

namespace mixer {

static_assert(kVector == kStateDim && kWarps * kDvPerWarp == kRows && kThreads == 32 * kWarps);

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
    // What the slots' states owe (GdnOwedLayer); null words: nothing, and no CTA asks.
    const __nv_bfloat16* owed_key;   // [128, Hq, owed_width, places]
    const __nv_bfloat16* owed_value; // [128, Hv, owed_width, places]
    const uint2* owed_gate;          // [Hv, owed_width, places]
    const std::int32_t* owed_words;  // [slots]
    std::int32_t owed_width;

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

__device__ __forceinline__ unsigned bf16x2_bits(float a, float b) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    return load_vec<unsigned>(&pair);
}

// The causal convolution of four neighbouring channels at one token, oldest tap first. The call's
// own rows leave before the sequence's slot is known, its history after.
template <bool Sides, bool Select, class StateT>
__device__ __forceinline__ uint2 mix_convolve(const MixCall<StateT>& c, int batch, int channel,
                                              int token, const std::int32_t& slot) {
    const std::int64_t channels = c.channels();
    const __nv_bfloat16* tokens =
        c.projected + static_cast<std::int64_t>(batch) * c.width * channels + channel;
    const int parent = c.template parent<Sides>(batch, token);
    uint2 row[4], weight[4];
    if constexpr (Select) {
        // Each tap is in exactly one of two allocations. Select the sequence and the
        // physical row before loading, even when lanes straddle the history boundary.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at     = i == 3 ? token : parent + i - 2;
            weight[i]        = load_vec<uint2>(c.conv_weight + i * channels + channel);
            const auto* base = at < 0 ? c.conv_states : c.projected;
            const auto first = at < 0 ? 3LL * slot + 3 : static_cast<std::int64_t>(batch) * c.width;
            row[i]           = load_vec<uint2>(base + (first + at) * channels + channel);
        }
    } else {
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

// A release publishes all the CTA's stores before its arrival. Each acquire reads
// the previous arrival, so the final reader acquires all earlier publications.
__device__ __forceinline__ unsigned mix_arrive(unsigned* word, unsigned limit) {
    unsigned before;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0,[%1],%2;"
                 : "=r"(before)
                 : "l"(word), "r"(limit)
                 : "memory");
    return before;
}

// A convolving CTA: a warp makes the query or the key of a head at a token, in the lanes' order,
// and its inverse norm. With per-head publication no CTA straddles two Q/K heads.
template <bool Sides, bool Select, bool PerHead, class StateT>
__device__ __forceinline__ void mix_vectors(const MixCall<StateT>& c, int index) {
    const int lane = threadIdx.x & 31;
    int vector, kind, token, row; // a head of a sequence
    if constexpr (PerHead) {
        // One or two CTAs per head for the short window.
        const int warp    = threadIdx.x >> 5;
        const bool second = c.width > 2;
        row               = second ? index / 2 : index;
        token             = (second ? 2 * (index & 1) : 0) + (warp >> 1);
        kind              = warp & 1;
        vector            = (row * c.width + token) * 2 + kind;
    } else {
        vector = index * mixer::kWarps + (threadIdx.x >> 5);
        kind   = vector & 1;
        token  = (vector >> 1) % c.width;
        row    = (vector >> 1) / c.width;
    }
    if (PerHead ? token < c.width : row < c.heads.H_qk * c.batches) {
        const int batch = row / c.heads.H_qk, head = row - batch * c.heads.H_qk;
        const std::int32_t slot = c.initial_slots[batch], valid = c.valid(batch);
        const int channel = (kind * c.heads.H_qk + head) * kStateDim + 4 * lane;
        const uint2 bits  = mix_convolve<Sides, Select>(c, batch, channel, token, slot);
        if (token < valid) {
            const Float4 v = floats_of(bits);
            float squares  = 0.0f;
#pragma unroll
            for (int k = 0; k < kQkPerLane; ++k) { squares += v.at[k] * v.at[k]; }
            const float inverse = rsqrtf(warp_sum(squares) + kQkL2NormEps);
            store_vec(c.vectors[kind] + static_cast<std::int64_t>(vector >> 1) * kStateDim +
                          lane_place(lane),
                      bits);
            if (lane == 0) { c.inverses[vector] = kind == 0 ? inverse * c.scale : inverse; }
            if (kind == 1) {
                const std::int64_t column = static_cast<std::int64_t>(batch) * c.width + token;
                store_vec(c.key_record + (column * c.heads.H_qk + head) * kStateDim + 4 * lane,
                          bits);
            }
        }
    }
    if constexpr (PerHead) {
        // Each value head reads exactly one Q/K head. Its counter first counts
        // those producers and then the eight readers, returning to zero.
        __syncthreads();
        const int group      = c.heads.group_size();
        const unsigned limit = mixer::producers_per_head(c.width) + mixer::kTiles - 1;
        static_assert(mixer::kMostHeads < mixer::kThreads);
        const int i = threadIdx.x;
        if (i < group) { mix_arrive(c.arrivals + row * group + i, limit); }
    } else {
        c.count();
    }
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

// A masked call stages the four adjacent value packets of a token
// together. Short calls keep a full warp along the time axis.
template <bool Sides, bool Together, bool Select, class StateT>
__device__ __forceinline__ void mix_values(const MixStage& stage, const MixCall<StateT>& c,
                                           const MixTile& t) {
    static_assert(mixer::kWarps == 4);
    const int warp = Together ? (threadIdx.x & 3) : (threadIdx.x >> 5);
    const int row  = t.rows + warp * kDvPerWarp;
    for (int token = Together ? (threadIdx.x >> 2) : (threadIdx.x & 31); token < t.valid;
         token += kWarpSize) {
        const std::int64_t head = (t.column + token) * c.heads.H_v + t.head;
        if (warp == 0) {
            const RawGatePair gate  = load_source_gate(c.g, c.beta, head);
            stage.scalars(token)[0] = expf(gate.g);
            stage.scalars(token)[1] = gate.beta;
            if (t.rows == 0) { c.gate_record[head] = gate.bits; }
        }
        const uint2 bits = mix_convolve<Sides, Select>(
            c, t.batch, 2 * c.qk_rows() + t.head * kStateDim + row, token, t.slot);
        store_vec(stage.values(token) + warp * kDvPerWarp, bits);
        store_vec(c.value_record + head * kStateDim + row, bits);
    }
}

// The queries and keys of the CTA's head, once the grid's first CTAs have made them all.
template <bool PerHead, class StateT>
__device__ __forceinline__ void mix_fetch(const MixStage& stage, const MixCall<StateT>& c,
                                          const MixTile& t, int convolvers) {
    constexpr int kChunks = kStateDim / 8; // of 16 bytes, a vector
    const std::int64_t first =
        (static_cast<std::int64_t>(t.batch) * c.heads.H_qk + t.qk_head) * c.width;
    const int tid = threadIdx.x;
    if (tid == 0) {
        if constexpr (PerHead) {
            const unsigned* ready = c.arrivals + t.batch * c.heads.H_v + t.head;
            unsigned count;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0,[%1];"
                             : "=r"(count)
                             : "l"(ready)
                             : "memory");
            } while (count < static_cast<unsigned>(mixer::producers_per_head(c.width)));
        } else {
            while (c.counted() < convolvers) {}
        }
    }
    __syncthreads();
    for (int i = tid; i < 2 * t.valid * kChunks; i += mixer::kThreads) {
        const int token = i / (2 * kChunks), kind = i / kChunks & 1, chunk = i % kChunks;
        store_vec(stage.vector(token, kind) + chunk * 8,
                  load_vec<uint4>(c.vectors[kind] + (first + token) * kStateDim + chunk * 8));
    }
    if (tid < 2 * t.valid) { stage.scalars(tid >> 1)[3 - (tid & 1)] = c.inverses[2 * first + tid]; }
    if constexpr (!PerHead) {
        // Every CTA of the original grid has its turn in the ticket.
        if (tid == 0) { atomicInc(c.ticket, gridDim.x - 1); }
    }
    __syncthreads();
}

// The recurrence over the staged tokens, in recurrent.cuh's arithmetic. A token's output and the
// next token's product read the same state, so one reduction gives both.
template <bool Sides, class StateT, int Masks, class Stage = MixStage>
struct MixRecurrence {
    const MixCall<StateT>& c;
    const Stage& stage;
    const MixTile& t;
    const int lane, row; // its lane and its row of the output

    __device__ __forceinline__ void load(LaneVector& out, int token, int kind) const {
        load_lane_vector(out, stage.vector(token, kind), lane);
    }

    // `to`: `from` past the transition of `token`, whose product with its key `mine` holds.
    __device__ __forceinline__ void step(LaneState& to, const LaneState& from,
                                         const LaneVector& key, int token, float mine) const {
        lane_transition(to, from, key, load_vec<float4>(stage.scalars(token)), mine,
                        __bfloat162float(stage.values(token)[row - t.rows]), lane, 8, 4);
    }

    __device__ __forceinline__ void publish(int token, float mine) const {
        if ((lane & 11) == 0) {
            const auto v = __float2bfloat16(mine * stage.scalars(token)[3]);
            if constexpr (requires { stage.output(token); }) {
                stage.output(token)[row] = v;
            } else {
                c.recurrent[((t.column + token) * c.heads.H_v + t.head) * kStateDim + row] = v;
            }
        }
    }

    // A side column starts with its parent's state and leaves it untouched.
    __device__ __forceinline__ void branch(const LaneState& state, int side) const {
        LaneVector vector;
        LaneState own;
        float sums[4]{};
        load(vector, side, 1);
        lane_products(state, vector, sums + 2);
        step(own, state, vector, side, mix_sum(sums, lane));
        load(vector, side, 0);
        lane_products(own, vector, sums);
        publish(side, mix_sum(sums, lane));
    }

    __device__ __forceinline__ void sides(const LaneState& state, int chain, int parent, int first,
                                          int second) const {
        if constexpr (Masks == 0) {
            for (int side = chain; side < t.valid; ++side) {
                if (c.template parent<true>(t.batch, side) == parent) branch(state, side);
            }
        } else if (chain < t.valid) {
            // Visit the matches in order, even across the 32-column boundary.
            unsigned lo = __ballot_sync(kFullWarpMask, first == parent);
            unsigned hi = 0;
            if constexpr (Masks == 2) hi = __ballot_sync(kFullWarpMask, second == parent);
            while (lo || hi) {
                const int side = lo ? __ffs(lo) - 1 : kWarpSize + __ffs(hi) - 1;
                if (lo)
                    lo &= lo - 1;
                else
                    hi &= hi - 1;
                branch(state, side);
            }
        }
    }

    __device__ __forceinline__ void run(LaneState& state) const {
        const int chain = Sides ? c.chain_columns[t.batch] : t.valid;
        // Each lane reads at most two parent positions for the whole chain.
        // Never consult places for a padded column, including an empty row.
        static_assert(mixer::most_tokens(1) <= 2 * kWarpSize);
        int first = -1, second = -1;
        if constexpr (Masks != 0) {
            static_assert(Sides);
            const auto parent_of = [&](int side) {
                return side >= chain && side < t.valid
                           ? c.places[t.column + side] - c.places[t.column] - 1
                           : -1;
            };
            first = parent_of(lane);
            if constexpr (Masks == 2) second = parent_of(lane + kWarpSize);
        }
        LaneVector key, query;
        float sums[4]{};
        load(key, 0, 1);
        lane_products(state, key, sums + 2);
        float mine = mix_sum(sums, lane);
        for (int token = 0; token < chain; ++token) {
            step(state, state, key, token, mine);
            load(query, token, 0);
            lane_products(state, query, sums);
            if (token + 1 < chain) {
                load(key, token + 1, 1);
                lane_products(state, key, sums + 2);
            }
            mine = mix_sum(sums, lane);
            publish(token, mine);
            if constexpr (Sides) { sides(state, chain, token, first, second); }
        }
    }
};

// The gated norm of a head's rows at the tokens from `begin` on, a token a warp, in
// rmsnorm_warp_bf16x2_kernel's order of sums. A warp's tokens are read at once.
template <RmsEpilogue Gate, int kTokens, class StateT>
__device__ __forceinline__ void mix_norm(const MixCall<StateT>& c, const MixTile& t, int begin) {
    constexpr int kPairs = kStateDim / 2, kPairsPerLane = kPairs / kWarpSize;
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

// What storing a state and loading it again makes of it.
__device__ __forceinline__ float stored(float value, const float*) { return value; }

__device__ __forceinline__ float stored(float value, const __half*) {
    return __half2float(__float2half_rn(value));
}

__device__ __forceinline__ float stored(float value, const __nv_bfloat16*) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

// The transitions the tile's state owes, as recurrent_fold_kernel runs them: the same bytes go to
// the slot, and the lanes hold what a load of them would give. `at`: shared memory of owed_width
// transitions.
template <class StateT>
__device__ __forceinline__ void mix_owed(const MixCall<StateT>& c, const MixTile& t, char* at,
                                         LaneState& state, StateT* head) {
    const int word  = c.owed_words[t.slot];
    const int count = word & 255;
    if (count == 0) { return; }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const std::int64_t first = std::int64_t{word >> 8} * c.owed_width;
    const FoldStage stage{at};
    for (int i = tid; i < 2 * count; i += mixer::kThreads) { // eight values
        const int token = i >> 1, eight = 8 * (i & 1);
        store_vec(stage.values(token) + eight,
                  load_vec<uint4>(c.owed_value +
                                  ((first + token) * c.heads.H_v + t.head) * kStateDim + t.rows +
                                  eight));
    }
    if (tid < count) {
        const RawGatePair gate =
            load_record_gate(c.owed_gate, (first + tid) * c.heads.H_v + t.head);
        stage.gate(tid)[0] = expf(gate.g);
        stage.gate(tid)[1] = gate.beta;
    }
    for (int token = warp; token < count; token += mixer::kWarps) { // a key a warp
        const uint2 bits = load_vec<uint2>(
            c.owed_key + ((first + token) * c.heads.H_qk + t.qk_head) * kStateDim + 4 * lane);
        const Float4 k   = floats_of(bits);
        float squares[1] = {0.0f};
#pragma unroll
        for (int i = 0; i < kQkPerLane; ++i) { squares[0] += k.at[i] * k.at[i]; }
        warp_sum_all(squares);
        store_vec(stage.key(token) + lane_place(lane), bits);
        if (lane == 0) { stage.gate(token)[2] = rsqrtf(squares[0] + kQkL2NormEps); }
    }
    __syncthreads();
    const int own = warp * kDvPerWarp + (lane >> 4) * 2 + ((lane >> 3) & 1);
    for (int token = 0; token < count; ++token) {
        LaneVector key;
        float sums[kLaneRows];
        load_lane_vector(key, stage.key(token), lane);
        lane_products(state, key, sums);
        const float sum = fold_sum(sums, lane);
        lane_transition(state, state, key, load_vec<float4>(stage.gate(token)), sum,
                        __bfloat162float(stage.values(token)[own]), lane, 0, 8);
    }
    store_lanes(state, head, t.rows + warp * kDvPerWarp, lane);
#pragma unroll
    for (int r = 0; r < kLaneRows; ++r) {
#pragma unroll
        for (int k = 0; k < kLaneColumns; ++k) {
            state[r][k] = stored(state[r][k], static_cast<const StateT*>(nullptr));
        }
    }
}

// Grid: producer CTAs, then mixer::kTiles a value head and sequence; shared memory
// width * mixer::kStageBytes, and with Owing owed_width * kFoldStageBytes past them. Sides: a call
// with side columns, which cost the others registers. Owing: the states may owe transitions.
template <RmsEpilogue Gate, bool Sides, class StateT, int Masks, bool Select, bool PerHead = false,
          bool Owing = false>
__device__ __forceinline__ void mix_record(const MixCall<StateT>& c) {
    static_assert(!PerHead || !Sides);
    const int convolvers = PerHead ? mixer::head_convolvers(c.heads.H_qk, c.width, c.batches)
                                   : mixer::convolvers(c.heads.H_qk, c.width, c.batches);
    const int index      = static_cast<int>(blockIdx.x) - convolvers;
    if (index < 0) {
        pdl::wait_for_dependencies();
        mix_vectors<Sides, Select, PerHead>(c, blockIdx.x);
        return;
    }
    extern __shared__ __align__(16) char smem[];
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
    const int row0 = t.rows + warp * kDvPerWarp; // the warp's four
    const StateT* const head =
        c.states +
        (static_cast<std::int64_t>(t.slot) * c.heads.H_v + t.head) * kStateDim * kStateDim;
    // A padded sequence still participates in ticket and head completion. None
    // of its recurrent values are consumed by the gated norm.
    if (!Select || t.valid > 0) { load_lanes(state, head, row0, lane); }
    pdl::wait_for_dependencies();
    mix_values<Sides, (Masks != 0 || Select), Select>(stage, c, t);
    if constexpr (Owing) {
        if (t.valid > 0) { // a padded row's slot is nobody's
            mix_owed(c, t, smem + c.width * mixer::kStageBytes, state, const_cast<StateT*>(head));
        }
    }
    mix_fetch<PerHead>(stage, c, t, convolvers);
    if (!Select || t.valid > 0) {
        MixRecurrence<Sides, StateT, Masks>{c, stage, t, lane,
                                            row0 + (lane >> 4) * 2 + ((lane >> 2) & 1)}
            .run(state);
    }
    if constexpr (!PerHead) { __threadfence(); }
    __syncthreads();
    auto* last = reinterpret_cast<int*>(smem);
    if (threadIdx.x == 0) {
        unsigned* arrivals = c.arrivals + t.batch * c.heads.H_v + t.head;
        if constexpr (PerHead) {
            // No reader can arrive before all the producers. When this word
            // wraps, every tile has finished polling and has published its rows.
            const unsigned limit = mixer::producers_per_head(c.width) + mixer::kTiles - 1;
            *last                = mix_arrive(arrivals, limit) == limit;
        } else {
            *last = atomicInc(arrivals, mixer::kTiles - 1) == mixer::kTiles - 1;
        }
    }
    __syncthreads();
    if (*last) {
        constexpr int per_warp = PerHead ? 1 : mixer::kNormTokens;
        for (int token = 0; token < c.width; token += per_warp * mixer::kWarps) {
            mix_norm<Gate, per_warp>(c, t, token);
        }
    }
}

// Keep the original launch bound on small grids. Even setting a minimum of
// one resident CTA can increase register allocation on a short verify call.
template <RmsEpilogue Gate, bool Sides, class StateT, int Masks = 0>
__global__ void __launch_bounds__(mixer::kThreads)
    gdn_mix_record_kernel(const __grid_constant__ MixCall<StateT> c) {
    mix_record<Gate, Sides, StateT, Masks, false>(c);
}

template <RmsEpilogue Gate, bool Sides>
__global__ void __launch_bounds__(mixer::kThreads, 8)
    gdn_mix_packed_kernel(const __grid_constant__ MixCall<__half> c) {
    mix_record<Gate, Sides, __half, 0, true>(c);
}

// Through four columns each warp normalizes at most one token.
template <RmsEpilogue Gate>
__global__ void __launch_bounds__(mixer::kThreads, 8)
    gdn_mix_record_short_kernel(const __grid_constant__ MixCall<__half> c) {
    mix_record<Gate, false, __half, 0, true, true>(c);
}

// The states may owe transitions. The fold's stage is the CTA's larger part, so eight an SM pays at
// every size of grid.
template <RmsEpilogue Gate, bool Sides, class StateT, int Masks = 0>
__global__ void __launch_bounds__(mixer::kThreads, 8)
    gdn_mix_owed_kernel(const __grid_constant__ MixCall<StateT> c) {
    mix_record<Gate, Sides, StateT, Masks, Masks == 0, false, true>(c);
}

#if NINFERNO_BUILD_ARCH >= 80
// What a CTA with all 128 rows of a head stages of a token: its query, key and value, as MixStage,
// and the readout `y`, which stays in shared memory until a warp normalizes it.
struct MixHeadStage {
    struct alignas(16) Token {
        __nv_bfloat16 qk[2][kStateDim];
        float f[4];
        __nv_bfloat16 v[kStateDim], y[kStateDim];
    };

    Token* data;

    __device__ __forceinline__ __nv_bfloat16* vector(int token, int kind) const {
        return data[token].qk[kind];
    }

    __device__ __forceinline__ float* scalars(int token) const { return data[token].f; }

    __device__ __forceinline__ __nv_bfloat16* values(int token) const { return data[token].v; }

    __device__ __forceinline__ __nv_bfloat16* output(int token) const { return data[token].y; }
};

// A head's whole mix in one CTA (DECISIONS 422): a warp has four rows of the state. Of the first
// 3 T warps each convolves one vector of a token: the query, the key or the value. Heads that share
// a key each make it, and the first of them records it, so no CTA waits for another.
template <RmsEpilogue Gate>
__global__ void __launch_bounds__(1024)
    gdn_mix_head_kernel(const __grid_constant__ MixCall<__half> c) {
    constexpr int Pairs = kStateDim / 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = warp * kDvPerWarp, batch = blockIdx.x / c.heads.H_v;
    const int head = blockIdx.x - batch * c.heads.H_v, qk = c.heads.qk_head(head);
    const MixTile t{
        batch, head, qk, 0, c.initial_slots[batch], c.valid(batch), std::int64_t(batch) * c.width};
    extern __shared__ __align__(16) unsigned char storage[];
    const MixHeadStage stage{reinterpret_cast<MixHeadStage::Token*>(storage)};
    LaneState state;
    if (t.valid > 0) {
        load_lanes(state,
                   c.states + (std::int64_t(t.slot) * c.heads.H_v + head) * kStateDim * kStateDim,
                   row, lane);
    }
    pdl::wait_for_dependencies();
    const int token = warp / 3, kind = warp % 3;
    if (token < t.valid) {
        const auto column = t.column + token;
        const int vector  = kind < 2 ? kind * c.heads.H_qk + qk : 2 * c.heads.H_qk + head;
        const uint2 bits =
            mix_convolve<false, true>(c, batch, vector * kStateDim + 4 * lane, token, t.slot);
        float* scalar = stage.scalars(token);
        if (kind < 2) {
            const Float4 v = floats_of(bits);
            float squares  = 0.0f;
#    pragma unroll
            for (int k = 0; k < kQkPerLane; ++k) { squares += v.at[k] * v.at[k]; }
            const float inverse = rsqrtf(warp_sum(squares) + kQkL2NormEps);
            store_vec(stage.vector(token, kind) + lane_place(lane), bits);
            if (lane == 0) { scalar[3 - kind] = kind == 0 ? inverse * c.scale : inverse; }
            if (kind == 1 && head == qk * c.heads.group_size()) {
                store_vec(c.key_record + (column * c.heads.H_qk + qk) * kStateDim + 4 * lane, bits);
            }
        } else {
            const auto hv = column * c.heads.H_v + head;
            store_vec(stage.values(token) + lane * 4, bits);
            store_vec(c.value_record + hv * kStateDim + lane * 4, bits);
            if (lane == 0) {
                const RawGatePair gate = load_source_gate(c.g, c.beta, hv);
                scalar[0]              = expf(gate.g);
                scalar[1]              = gate.beta;
                c.gate_record[hv]      = gate.bits;
            }
        }
    }
    __syncthreads();
    if (t.valid > 0) {
        MixRecurrence<false, __half, 0, MixHeadStage>{c, stage, t, lane,
                                                      row + (lane >> 4) * 2 + ((lane >> 2) & 1)}
            .run(state);
    }
    __syncthreads();
    if (warp < c.width) {
        int out_head = head;
        if (c.groups > 0) {
            const int per = c.heads.H_v / c.groups;
            out_head      = (head % per) * c.groups + head / per;
        }
        const auto start = (t.column + warp) * c.heads.H_v;
        float sums[1]{};
        float2 xx[2], zz[2], weights[2];
#    pragma unroll
        for (int k = 0; k < 2; ++k) {
            int at        = lane + k * 32;
            unsigned bits = 0;
            if (warp < t.valid) bits = load_vec<unsigned>(stage.output(warp) + 2 * at);
            xx[k]      = bf16x2_bits_to_float2(bits);
            zz[k]      = __bfloat1622float2(c.gate[(start + head) * Pairs + at]);
            weights[k] = __bfloat1622float2(c.norm_weight[at]);
            sums[0] += xx[k].x * xx[k].x + xx[k].y * xx[k].y;
        }
        warp_sum_all(sums);
        const float inv = rsqrtf(sums[0] / float(kStateDim) + c.eps);
#    pragma unroll
        for (int k = 0; k < 2; ++k) {
            const auto x = xx[k], z = zz[k];
            c.out[(start + out_head) * Pairs + lane + 32 * k] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Gate>(x.x, inv, weights[k].x, z.x),
                                      rmsnorm_epilogue<Gate>(x.y, inv, weights[k].y, z.y));
        }
    }
}

#endif

} // namespace ninferno::ops::detail::gated_delta_net
