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
    const auto kernel = q.ne[2] >= kDirectStageMinTokens
                            ? recurrent_bf16_staged_kernel<NormalizeQK, StateT>
                            : recurrent_bf16_direct_kernel<NormalizeQK, StateT>;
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
// During verification the expanded inputs are [128,H,N,B]. Only
// the last readout of each token and real value rows are consumed.
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_verify_kernel(DirectAccess<float> access, const int* slots, int steps, int value_dim) {
    const auto coord = access.coordinates();
    if (coord.dv_base >= value_dim) return;
    const auto row    = blockIdx.y;
    const auto offset = std::int64_t(row) * access.width * access.heads.H_v;
    access.state_read += std::int64_t(slots[row]) * access.heads.H_v * kStateDim * kStateDim;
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
}


} // namespace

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
    gdp_verify_kernel<<<grid, block, 0, stream>>>(access, static_cast<const int*>(slots.data),
                                                  steps, value_dim);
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
