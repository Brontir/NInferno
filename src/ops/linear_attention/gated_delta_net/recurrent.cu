#include "ops/linear_attention/gated_delta_net/recurrent.cuh"

#include "ops/linear_attention/gated_delta_net/fold.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::gated_delta_net {
namespace {

static_assert(sizeof(GdnReplayFoldKernelRow) == 16);
static_assert(alignof(GdnReplayFoldKernelRow) == 16);
static_assert(sizeof(GdnReplayFoldKernelRows) == 128);
static_assert(alignof(GdnReplayFoldKernelRows) == 16);
static_assert(std::is_trivially_copyable_v<GdnReplayFoldKernelRows>);

// Calls fn with a null pointer of the state's element type: FP32, BF16 or FP16 (GdnStateStorage).
template <class Fn>
void with_state_type(DType dtype, Fn&& fn) {
    switch (dtype) {
    case DType::FP32:
        fn(static_cast<float*>(nullptr));
        return;
    case DType::BF16:
        fn(static_cast<__nv_bfloat16*>(nullptr));
        return;
    case DType::FP16:
        fn(static_cast<__half*>(nullptr));
        return;
    default:
        throw std::invalid_argument(
            "gated_delta_net: the recurrent state must be FP32, BF16 or FP16");
    }
}

template <bool NormalizeInputs, class StateT = float>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_bf16_lanes_kernel(const __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ k,
                                const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                                const float* __restrict__ beta,
                                const StateT* __restrict__ state_read,
                                StateT* __restrict__ state_write, __nv_bfloat16* __restrict__ out,
                                std::int32_t width, head_map heads, float scale) {
    const DirectAccess<StateT> access{q,           k,   v,     g,     beta, state_read,
                                      state_write, out, heads, width, scale};
    const RecurrentCoordinates coord = access.coordinates();
    const int lane = coord.lane, warp = coord.warp;
    // Lanes 0 and 4 of each half warp publish the two output rows.
    const int own = warp * kDvPerWarp + (lane >> 4) * 2 + ((lane >> 2) & 1);
    const int row = coord.state_tile * kBlockDv + own;
    LaneState state;
    load_lanes(state, access.state_read_base(coord), coord.dv_base, lane);
    pdl::wait_for_dependencies();
    constexpr int Tokens = kDirectStageTokens;
    __shared__ __align__(16) __nv_bfloat16 qbuf[Tokens][kStateDim], kbuf[Tokens][kStateDim];
    __shared__ __align__(16) __nv_bfloat16 vbuf[Tokens][kBlockDv];
    __shared__ __align__(16) float factor[Tokens][4];
    static_assert(Tokens <= kWarpSize * kNumWarps / 2);
    for (int first = 0; first < width;) {
        const int count = min(Tokens, width - first);
        const int tid   = warp * kWarpSize + lane;
        if (tid < count) {
            const auto gate = access.load_gate(coord, first + tid);
            factor[tid][0]  = expf(gate.g);
            factor[tid][1]  = gate.beta;
        }
        if (tid < 2 * count) {
            const int pos = tid / 2, shift = (tid & 1) * 8;
            store_vec(vbuf[pos] + shift, load_vec<uint4>(access.value_ptr(coord, first + pos) +
                                                         coord.state_tile * kBlockDv + shift));
        }
        // Place both halves of each vector together. Normalize once per
        // column and block, in the same XOR order as the direct recurrence.
        for (int pos = warp; pos < count; pos += kNumWarps) {
            const auto key = load_raw_qk_lane(access.key_ptr(coord, first + pos), coord.dqk_base);
            const auto query =
                load_raw_qk_lane(access.query_ptr(coord, first + pos), coord.dqk_base);
            store_vec(kbuf[pos] + lane_place(lane), key.bits);
            store_vec(qbuf[pos] + lane_place(lane), query.bits);
            float nk = 1.0f, nq = scale;
            if constexpr (NormalizeInputs) {
                float sums[2] = {};
#pragma unroll
                for (int c = 0; c < kQkPerLane; c++) {
                    sums[0] += key.value[c] * key.value[c];
                    sums[1] += query.value[c] * query.value[c];
                }
                warp_sum_all(sums);
                nk = rsqrtf(sums[0] + kQkL2NormEps);
                nq = rsqrtf(sums[1] + kQkL2NormEps) * scale;
            }
            if (lane == 0) {
                factor[pos][2] = nk;
                factor[pos][3] = nq;
            }
        }
        __syncthreads();
        LaneVector key, query;
        float sums[4]{};
        load_lane_vector(key, kbuf[0], lane);
        lane_products(state, key, sums + 2);
        float mine = mix_sum(sums, lane);
        // The current readout and the next key product share this state.
        // Leave the sums for the next update in the upper two quarters of each half warp.
#pragma unroll 4
        for (int pos = 0; pos < count; pos++) {
            const auto gate = load_vec<float4>(factor[pos]);
            lane_transition(state, state, key, gate, mine, __bfloat162float(vbuf[pos][own]), lane,
                            8, 4);
            load_lane_vector(query, qbuf[pos], lane);
            lane_products(state, query, sums);
            if (pos + 1 < count) {
                load_lane_vector(key, kbuf[pos + 1], lane);
                lane_products(state, key, sums + 2);
            }
            mine = mix_sum(sums, lane);
            if ((lane & 11) == 0)
                access.output_ptr(coord, first + pos)[row] = __float2bfloat16(mine * gate.w);
        }
        __syncthreads();
        first += count;
    }
    store_lanes(state, access.state_write_base(coord), coord.dv_base, lane);
}

template <bool NormalizeQK, class StateT>
void launch_recurrent_direct_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& state_read, Tensor& state_write, Tensor& out,
                                   cudaStream_t stream, bool state_loads_early) {
    const auto heads = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), 1, static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);
    const auto* qp = static_cast<const __nv_bfloat16*>(q.data);
    const auto* kp = static_cast<const __nv_bfloat16*>(k.data);
    const auto* vp = static_cast<const __nv_bfloat16*>(v.data);
    const auto* gp = static_cast<const float*>(g.data);
    const auto* bp = static_cast<const float*>(beta.data);
    const auto* sr = static_cast<const StateT*>(state_read.data);
    auto* sw       = static_cast<StateT*>(state_write.data);
    auto* op       = static_cast<__nv_bfloat16*>(out.data);
    // Where the device has PDL the state loads go out under the previous kernel's tail. A call of
    // several tokens streams its inputs through shared memory; the one-token decode call does not.
    auto kernel = q.ne[2] >= kDirectStageMinTokens
                      ? recurrent_bf16_staged_kernel<NormalizeQK, StateT>
                      : recurrent_bf16_direct_kernel<NormalizeQK, StateT>;
    // A single wave cannot hide the staging and the normalization: past it the lanes of the mixer
    // pair a token's readout with the next one's state product.
    if (q.ne[2] > 6 && static_cast<std::int64_t>(grid.x) * grid.z > device_class().sms) {
        kernel = recurrent_bf16_lanes_kernel<NormalizeQK, StateT>;
    }
    CUDA_CHECK(pdl::launch({grid, block, 0, stream},
                           device_class().features.pdl && state_loads_early, false, kernel, qp, kp,
                           vp, gp, bp, sr, sw, op, q.ne[2], heads, scale));
}

template <bool NormalizeInputs, class StateT>
void launch_recurrent_batch_update_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                         const Tensor& g, const Tensor& beta, float scale,
                                         Tensor& ssm_states, const Tensor& source_state_slots,
                                         const Tensor& destination_state_slots, Tensor& out,
                                         cudaStream_t stream, bool state_loads_early) {
    const auto heads = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), static_cast<unsigned>(q.ne[3]),
                    static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);
    const std::int64_t state_slot_stride =
        static_cast<std::int64_t>(kStateDim) * kStateDim * ssm_states.ne[2];
    const BatchUpdateAccess<StateT> access{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const StateT*>(ssm_states.data),
        static_cast<StateT*>(ssm_states.data),
        static_cast<const std::int32_t*>(source_state_slots.data),
        static_cast<const std::int32_t*>(destination_state_slots.data),
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        state_slot_stride,
        scale,
    };
    // Where the device has PDL the state loads go out under the previous kernel's tail, unless
    // that kernel writes them (state_loads_early false: NemoChonk's consecutive Householder steps
    // of one slot, #1608).
    CUDA_CHECK(pdl::launch({grid, block, 0, stream},
                           device_class().features.pdl && state_loads_early, false,
                           recurrent_batch_update_kernel<NormalizeInputs, StateT>, access));
}

} // namespace

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                      Tensor& out, cudaStream_t stream) {
    launch_recurrent_inout(q, k, v, g, beta, scale, normalize_qk, ssm_state, ssm_state, out,
                           stream);
}

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream, bool state_loads_early) {
    with_state_type(ssm_state_in.dtype, [&](auto* tag) {
        using StateT = std::remove_pointer_t<decltype(tag)>;
        if (normalize_qk) {
            launch_recurrent_direct_fixed<true, StateT>(q, k, v, g, beta, scale, ssm_state_in,
                                                        ssm_state_out, out, stream,
                                                        state_loads_early);
        } else {
            launch_recurrent_direct_fixed<false, StateT>(q, k, v, g, beta, scale, ssm_state_in,
                                                         ssm_state_out, out, stream,
                                                         state_loads_early);
        }
    });
}

void launch_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, Tensor& ssm_states,
                                   const Tensor& source_state_slots,
                                   const Tensor& destination_state_slots, Tensor& out,
                                   cudaStream_t stream, bool state_loads_early) {
    with_state_type(ssm_states.dtype, [&](auto* tag) {
        using StateT = std::remove_pointer_t<decltype(tag)>;
        if (normalize_qk) {
            launch_recurrent_batch_update_fixed<true, StateT>(
                q, k, v, g, beta, scale, ssm_states, source_state_slots, destination_state_slots,
                out, stream, state_loads_early);
        } else {
            launch_recurrent_batch_update_fixed<false, StateT>(
                q, k, v, g, beta, scale, ssm_states, source_state_slots, destination_state_slots,
                out, stream, state_loads_early);
        }
    });
}

template <class StateT, class Geometry>
void launch_replay_fold_with(const GdnReplayRecords& records,
                             LinearAttentionStateAllLayersView states,
                             const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                             cudaStream_t stream) {
    const FoldAccess<StateT, Geometry> access{
        static_cast<const __nv_bfloat16*>(records.key.data),
        static_cast<const __nv_bfloat16*>(records.value.data),
        reinterpret_cast<const uint2*>(records.gate.data),
        static_cast<const __nv_bfloat16*>(records.conv.data),
        static_cast<StateT*>(states.recurrent_layer0.data),
        static_cast<__nv_bfloat16*>(states.conv_layer0.data),
        states.recurrent_layer_stride_bytes / static_cast<std::int64_t>(sizeof(StateT)),
        states.conv_layer_stride_bytes / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        records.spec.record_capacity,
        records.spec.width,
        rows,
        records.spec.qk_heads,
        records.spec.value_heads,
        records.spec.conv_channels,
    };
    const dim3 grid(static_cast<unsigned>(records.spec.value_heads),
                    static_cast<unsigned>(active_rows),
                    static_cast<unsigned>(records.spec.layers * (kStateDim / kBlockDv)));
    const dim3 block(kWarpSize, kNumWarps, 1);
    int columns = 0;
    for (std::int32_t row = 0; row < active_rows; ++row) {
        columns = std::max(columns, static_cast<int>(rows.row[row].commit_columns));
    }
    const std::size_t shared = static_cast<std::size_t>(columns) * kFoldStageBytes;
    recurrent_fold_kernel<StateT, Geometry><<<grid, block, shared, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry>
bool fold_geometry_is(const GdnReplayRecords& records) {
    return records.spec.qk_heads == Geometry::kQkHeads &&
           records.spec.value_heads == Geometry::kValueHeads &&
           records.spec.conv_channels == Geometry::kConvChannels;
}

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        cudaStream_t stream) {
    // Compile-time geometries for the two Qwen 3.5 GDN shapes (27B: 16 x 48 heads, 10240 conv
    // channels; 35B-A3B: 16 x 32, 8192); any other stack folds with the runtime geometry.
    using Geometry16x48 = FoldGeometry<16, 48, 10240>;
    using Geometry16x32 = FoldGeometry<16, 32, 8192>;
    with_state_type(states.recurrent_layer0.dtype, [&](auto* tag) {
        using StateT = std::remove_pointer_t<decltype(tag)>;
        if (fold_geometry_is<Geometry16x48>(records)) {
            launch_replay_fold_with<StateT, Geometry16x48>(records, states, rows, active_rows,
                                                           stream);
        } else if (fold_geometry_is<Geometry16x32>(records)) {
            launch_replay_fold_with<StateT, Geometry16x32>(records, states, rows, active_rows,
                                                           stream);
        } else {
            launch_replay_fold_with<StateT, FoldGeometryRuntime>(records, states, rows,
                                                                 active_rows, stream);
        }
    });
}

void launch_owed_fold(const GdnReplayRecords& owed, LinearAttentionStateAllLayersView states,
                      std::int32_t slot, std::int32_t place, std::int32_t columns,
                      cudaStream_t stream) {
    // One row, whose records begin at its place.
    GdnReplayRecords row = owed;
    const auto past      = [&](Tensor& plane, std::int64_t column_bytes) {
        plane.data =
            static_cast<char*>(plane.data) + std::int64_t{place} * owed.spec.width * column_bytes;
    };
    past(row.key, std::int64_t{2} * kStateDim * owed.spec.qk_heads);
    past(row.value, std::int64_t{2} * kStateDim * owed.spec.value_heads);
    past(row.gate, std::int64_t{8} * owed.spec.value_heads);
    GdnReplayFoldKernelRows rows{};
    rows.row[0] = {slot, slot, columns, 0};
    launch_replay_fold(row, states, rows, 1, stream);
}

namespace {

// What a round's rows leave to the next one: every layer's history committed and the accepted
// transitions copied to the rows' places, a chain's columns and an accepted side column one after
// another.
struct OweAccess {
    const __nv_bfloat16* conv_record;
    const __nv_bfloat16* key_record;
    const __nv_bfloat16* value_record;
    const uint2* gate_record;
    __nv_bfloat16* conv_layer0;
    std::int64_t conv_layer_stride;
    __nv_bfloat16* owed_key;
    __nv_bfloat16* owed_value;
    uint2* owed_gate;
    std::int32_t* words; // GdnOwedLayer::slots
    std::int32_t record_capacity, width;
    std::int32_t places, owed_width;
    std::int32_t qk_heads, value_heads, conv_channels;
    std::int32_t place[8];
    GdnReplayFoldKernelRows rows;
};

// The CTA's share of a row and layer: kOweVectors vectors of 128 values, or of 32 heads' {g,beta}.
inline constexpr int kOweWarps = 4, kOweAtOnce = 4, kOweVectors = kOweWarps * kOweAtOnce;

// Grid: [history CTAs then CTAs of records, rows, layers].
__global__ void __launch_bounds__(kWarpSize* kOweWarps)
    gdn_owe_kernel(const __grid_constant__ OweAccess a) {
    const int layer = blockIdx.z, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const GdnReplayFoldKernelRow row = a.rows.row[blockIdx.y];
    const int count                  = row.commit_columns;
    if (count == 0) { return; }
    const int histories     = a.conv_channels / kStateDim;
    const int history_tiles = (histories + kOweVectors - 1) / kOweVectors;
    const std::int64_t from = (std::int64_t{layer} * a.record_capacity + blockIdx.y) * a.width;
    const auto column       = [&](int token) {
        return from + (row.last_column != 0 && token + 1 == count ? row.last_column : token);
    };
    const int tile = blockIdx.x;
    if (tile < history_tiles) {
        const std::int64_t channels = a.conv_channels;
        __nv_bfloat16* history =
            a.conv_layer0 + layer * a.conv_layer_stride + row.destination_state_slot * 3 * channels;
        uint2 kept[kOweAtOnce][3];
        const int first = tile * kOweVectors + warp * kOweAtOnce;
#pragma unroll
        for (int i = 0; i < kOweAtOnce; ++i) {
            const int channel = (first + i) * kStateDim + 4 * lane;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int token = count - 3 + j;
                kept[i][j]      = make_uint2(0, 0);
                if (first + i < histories) {
                    kept[i][j] = load_vec<uint2>(
                        token < 0 ? history + (3 + token) * channels + channel
                                  : a.conv_record + column(token) * channels + channel);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kOweAtOnce; ++i) {
            if (first + i >= histories) { break; }
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                store_vec(history + j * channels + (first + i) * kStateDim + 4 * lane, kept[i][j]);
            }
        }
        if (tile == 0 && layer == 0 && threadIdx.x == 0) {
            a.words[row.destination_state_slot] = count | a.place[blockIdx.y] << 8;
        }
        return;
    }
    const int gates       = (a.value_heads + kWarpSize - 1) / kWarpSize;
    const int each        = a.qk_heads + a.value_heads + gates; // vectors a column
    const std::int64_t to = (std::int64_t{layer} * a.places + a.place[blockIdx.y]) * a.owed_width;
    const int first       = (tile - history_tiles) * kOweVectors + warp * kOweAtOnce;
    uint2 kept[kOweAtOnce];
    uint2* target[kOweAtOnce];
#pragma unroll
    for (int i = 0; i < kOweAtOnce; ++i) {
        const int token = (first + i) / each;
        int vector      = (first + i) % each;
        target[i]       = nullptr;
        if (token >= count) { continue; }
        const auto copy = [&](const auto* source, auto* owed, std::int64_t heads, int at) {
            target[i] = reinterpret_cast<uint2*>(owed + (to + token) * heads + at);
            kept[i]   = load_vec<uint2>(source + column(token) * heads + at);
        };
        if (vector < a.qk_heads) {
            copy(a.key_record, a.owed_key, std::int64_t{a.qk_heads} * kStateDim,
                 vector * kStateDim + 4 * lane);
        } else if ((vector -= a.qk_heads) < a.value_heads) {
            copy(a.value_record, a.owed_value, std::int64_t{a.value_heads} * kStateDim,
                 vector * kStateDim + 4 * lane);
        } else {
            const int head = (vector - a.value_heads) * kWarpSize + lane;
            if (head < a.value_heads) { copy(a.gate_record, a.owed_gate, a.value_heads, head); }
        }
    }
#pragma unroll
    for (int i = 0; i < kOweAtOnce; ++i) {
        if (target[i] != nullptr) { *target[i] = kept[i]; }
    }
}

} // namespace

void launch_owe(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                const GdnReplayFoldKernelRows& rows, const std::int32_t (&places)[8],
                std::int32_t active_rows, const GdnReplayRecords& owed, const Tensor& words,
                cudaStream_t stream) {
    const GdnReplayRecordSpec& spec = records.spec;
    OweAccess a{
        static_cast<const __nv_bfloat16*>(records.conv.data),
        static_cast<const __nv_bfloat16*>(records.key.data),
        static_cast<const __nv_bfloat16*>(records.value.data),
        static_cast<const uint2*>(records.gate.data),
        static_cast<__nv_bfloat16*>(states.conv_layer0.data),
        states.conv_layer_stride_bytes / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        static_cast<__nv_bfloat16*>(owed.key.data),
        static_cast<__nv_bfloat16*>(owed.value.data),
        static_cast<uint2*>(owed.gate.data),
        static_cast<std::int32_t*>(words.data),
        spec.record_capacity,
        spec.width,
        owed.spec.record_capacity,
        owed.spec.width,
        spec.qk_heads,
        spec.value_heads,
        spec.conv_channels,
        {},
        rows,
    };
    int columns = 0;
    for (std::int32_t row = 0; row < active_rows; ++row) {
        a.place[row] = places[row];
        columns      = std::max(columns, static_cast<int>(rows.row[row].commit_columns));
    }
    const auto tiles = [](int vectors) { return (vectors + kOweVectors - 1) / kOweVectors; };
    const int vectors =
        spec.qk_heads + spec.value_heads + (spec.value_heads + kWarpSize - 1) / kWarpSize;
    const dim3 grid(
        static_cast<unsigned>(tiles(spec.conv_channels / kStateDim) + tiles(columns * vectors)),
        static_cast<unsigned>(active_rows), static_cast<unsigned>(spec.layers));
    gdn_owe_kernel<<<grid, kWarpSize * kOweWarps, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
// Each plane is [128,H,B] and the same B slots are selected for all
// planes. Intermediate readouts do not feed a transition.
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_decode_kernel(BatchUpdateAccess<float> access, int steps) {
    const auto coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::wait_for_dependencies();
    const auto stride = std::int64_t(gridDim.y) * access.heads.H_v;
    for (int t = 0; t < steps; ++t) {
        const auto gate  = access.load_gate(coord, 0);
        const auto key   = load_raw_qk_lane(access.key_ptr(coord, 0), coord.dqk_base);
        const auto value = load_value_lane(access.value_ptr(coord, 0), coord.lane, coord.dv_base);
        apply_gdn_transition<true>(state, key.value, value.value, gate.g, gate.beta);
        access.g += stride;
        access.beta += stride;
        access.k += stride * kStateDim;
        access.v += stride * kStateDim;
    }
    store_state_tile(state, access.state_write_base(coord), coord);
    access.q += (steps - 1) * stride * kStateDim;
    access.out += (steps - 1) * stride * kStateDim;
    OutputEffects::publish_output<true>(state, access, coord, 0);
}


} // namespace

void launch_gdp_decode(const GdpPlanes& in, Tensor& states, const Tensor& slots, Tensor& out,
                       cudaStream_t stream) {
    const int batch = slots.ne[0], h = in.q.ne[1];
    const auto* indices = static_cast<const int*>(slots.data);
    auto* pool          = static_cast<float*>(states.data);
    const BatchUpdateAccess<float> access{static_cast<const __nv_bfloat16*>(in.q.data),
                                          static_cast<const __nv_bfloat16*>(in.k.data),
                                          static_cast<const __nv_bfloat16*>(in.v.data),
                                          static_cast<const float*>(in.g.data),
                                          static_cast<const float*>(in.beta.data),
                                          pool,
                                          pool,
                                          indices,
                                          indices,
                                          static_cast<__nv_bfloat16*>(out.data),
                                          head_map::of(h, h),
                                          std::int64_t(kStateDim) * kStateDim * h,
                                          in.scale};
    const dim3 grid(h, batch, kStateDim / kBlockDv), block(kWarpSize, kNumWarps);
    gdp_decode_kernel<<<grid, block, 0, stream>>>(access, in.q.ne[2] / batch);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
// During verification and row-major prefill the expanded inputs are [128,H,N,B]. Only
// the last readout of each token is consumed. Prefill commits every
// state row, including the padded ones. Verification is read-only.
template <bool Commit>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_row_kernel(DirectAccess<float> access, const int* slots, int steps, int value_dim,
                   int first_row) {
    const auto coord = access.coordinates();
    if (coord.dv_base >= value_dim) return;
    const auto row    = blockIdx.y + first_row;
    const auto offset = std::int64_t(row) * access.width * access.heads.H_v;
    const auto plane  = std::int64_t(slots[row]) * access.heads.H_v * kStateDim * kStateDim;
    access.state_read += plane;
    if constexpr (Commit) access.state_write += plane;
    access.q += offset * kStateDim;
    access.k += offset * kStateDim;
    access.v += offset * kStateDim;
    access.g += offset;
    access.beta += offset;
    access.out += offset * kStateDim;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    int end = steps;
    for (int t = 0; t < access.width; ++t) {
        const auto gate  = access.load_gate(coord, t);
        const auto key   = load_raw_qk_lane(access.key_ptr(coord, t), coord.dqk_base);
        const auto value = load_value_lane(access.value_ptr(coord, t), coord.lane, coord.dv_base);
        apply_gdn_transition<true>(state, key.value, value.value, gate.g, gate.beta);
        if (t + 1 == end) {
            OutputEffects::publish_output<true>(state, access, coord, t);
            end += steps;
        }
    }
    if constexpr (Commit) store_state_tile(state, access.state_write_base(coord), coord);
}


} // namespace

void launch_gdp_prefill(const GdpPlanes& in, Tensor& states, const Tensor& slots, int steps,
                        Tensor& out, cudaStream_t stream) {
    const int batch = slots.ne[0], h = in.q.ne[1];
    const DirectAccess<float> access{static_cast<const __nv_bfloat16*>(in.q.data),
                                     static_cast<const __nv_bfloat16*>(in.k.data),
                                     static_cast<const __nv_bfloat16*>(in.v.data),
                                     static_cast<const float*>(in.g.data),
                                     static_cast<const float*>(in.beta.data),
                                     static_cast<const float*>(states.data),
                                     static_cast<float*>(states.data),
                                     static_cast<__nv_bfloat16*>(out.data),
                                     head_map::of(h, h),
                                     in.q.ne[2] / batch,
                                     in.scale};
    // Each row may depend on the previous row's stores. Use ordinary
    // stream order for both the slot index and the entire state tile.
    const dim3 grid(h, 1, kStateDim / kBlockDv), block(kWarpSize, kNumWarps);
    for (int row = 0; row < batch; ++row) {
        gdp_row_kernel<true><<<grid, block, 0, stream>>>(
            access, static_cast<const int*>(slots.data), steps, kStateDim, row);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_gdp_verify(const GdpPlanes& in, const Tensor& states, const Tensor& slots, int steps,
                       int value_dim, Tensor& out, cudaStream_t stream) {
    const int batch = slots.ne[0], h = in.q.ne[1];
    const DirectAccess<float> access{static_cast<const __nv_bfloat16*>(in.q.data),
                                     static_cast<const __nv_bfloat16*>(in.k.data),
                                     static_cast<const __nv_bfloat16*>(in.v.data),
                                     static_cast<const float*>(in.g.data),
                                     static_cast<const float*>(in.beta.data),
                                     static_cast<const float*>(states.data),
                                     nullptr,
                                     static_cast<__nv_bfloat16*>(out.data),
                                     head_map::of(h, h),
                                     in.q.ne[2] / batch,
                                     in.scale};
    const dim3 grid(h, batch, (value_dim + kBlockDv - 1) / kBlockDv), block(kWarpSize, kNumWarps);
    gdp_row_kernel<false><<<grid, block, 0, stream>>>(access, static_cast<const int*>(slots.data),
                                                      steps, value_dim, 0);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
// A committed transition publishes the complete state, but no
// expanded query or token readout feeds the committed state.
template <int Steps>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_commit_window_kernel(DirectAccess<float> access) {
    const auto coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    RawGatePair gate[Steps];
    RawQkLane key[Steps];
    RawValueLane value[Steps];
#pragma unroll
    for (int t = 0; t < Steps; ++t) {
        gate[t]  = access.load_gate(coord, t);
        key[t]   = load_raw_qk_lane(access.key_ptr(coord, t), coord.dqk_base);
        value[t] = load_value_lane(access.value_ptr(coord, t), coord.lane, coord.dv_base);
    }
#pragma unroll
    for (int t = 0; t < Steps; ++t) {
        apply_gdn_transition<true>(state, key[t].value, value[t].value, gate[t].g, gate[t].beta);
    }
    store_state_tile(state, access.state_write_base(coord), coord);
}


} // namespace

void launch_gdp_commit(const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                       const Tensor& source, Tensor& destination, cudaStream_t stream) {
    const int h = k.ne[1], t = k.ne[2];
    const DirectAccess<float> access{nullptr,
                                     static_cast<const __nv_bfloat16*>(k.data),
                                     static_cast<const __nv_bfloat16*>(v.data),
                                     static_cast<const float*>(g.data),
                                     static_cast<const float*>(beta.data),
                                     static_cast<const float*>(source.data),
                                     static_cast<float*>(destination.data),
                                     nullptr,
                                     head_map::of(h, h),
                                     t,
                                     0.0F};
    const dim3 grid(h, 1, kStateDim / kBlockDv), block(kWarpSize, kNumWarps);
    auto kernel = gdp_commit_window_kernel<2>;
    switch (t) {
    case 3:
        kernel = gdp_commit_window_kernel<3>;
        break;
    case 4:
        kernel = gdp_commit_window_kernel<4>;
        break;
    case 5:
        kernel = gdp_commit_window_kernel<5>;
        break;
    case 6:
        kernel = gdp_commit_window_kernel<6>;
        break;
    }
    kernel<<<grid, block, 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::gated_delta_net
