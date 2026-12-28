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
    // two to six tokens keeps its aligned inputs in registers. Larger calls use shared memory.
    auto kernel = q.ne[2] >= kDirectStageMinTokens
                      ? recurrent_bf16_staged_kernel<NormalizeQK, StateT>
                      : recurrent_bf16_direct_kernel<NormalizeQK, StateT>;
    if (reinterpret_cast<std::uintptr_t>(vp) % alignof(Bf16x4Pack) == 0) {
        switch (q.ne[2]) {
        case 2:
            kernel = recurrent_bf16_register_kernel<NormalizeQK, StateT, 2>;
            break;
        case 3:
            kernel = recurrent_bf16_register_kernel<NormalizeQK, StateT, 3>;
            break;
        case 4:
            kernel = recurrent_bf16_register_kernel<NormalizeQK, StateT, 4>;
            break;
        case 5:
            kernel = recurrent_bf16_register_kernel<NormalizeQK, StateT, 5>;
            break;
        case 6:
            kernel = recurrent_bf16_register_kernel<NormalizeQK, StateT, 6>;
            break;
        default:
            break;
        }
    }
    // A single wave cannot hide the staging and normalization work. The
    // short column kernels keep their existing register windows.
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

} // namespace ninferno::ops::detail::gated_delta_net
