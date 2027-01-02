// ninferno::ops - causal_conv1d launcher: grid/block/stream configuration + kernel launch.
#include "ops/launcher/causal_conv1d.h"

#include "ops/common/math.h"
#include "ops/common/arch_limits.h"
#include "ops/kernel/causal_conv1d.cuh"
#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops::detail {

// The shared-memory small-T routes launch one thread per channel and token in one block, so the
// bound and the channel tile together may not exceed the hardware block ceiling.
static_assert(kCausalConvChannelTile * kCausalConvParallelMaxTokens <= 1024,
              "small-T block would exceed 1024 threads");
namespace {

int grid_for(std::int64_t n, int block, const char* label) {
    const std::int64_t grid = div_up(n, static_cast<std::int64_t>(block));
    if (grid > std::numeric_limits<int>::max()) {
        throw std::overflow_error(std::string("causal_conv1d: ") + label +
                                  " grid exceeds CUDA limit");
    }
    return static_cast<int>(std::max<std::int64_t>(1, grid));
}

int prefill_output_grid_for(std::int32_t C, std::int32_t T, int block) {
    const std::int64_t c_blocks =
        div_up(static_cast<std::int64_t>(C), static_cast<std::int64_t>(block));
    const std::int64_t grid = c_blocks * static_cast<std::int64_t>(T);
    if (grid > std::numeric_limits<int>::max()) {
        throw std::overflow_error("causal_conv1d: prefill output grid exceeds CUDA limit");
    }
    return static_cast<int>(std::max<std::int64_t>(1, grid));
}

template <class Output>
void launch_short(const Tensor& x, const Tensor& weight, const Tensor& state_in, Tensor& state_out,
                  Output out, int C, int T, bool release, cudaStream_t stream) {
    const auto* src     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w       = static_cast<const __nv_bfloat16*>(weight.data);
    const auto* initial = static_cast<const __nv_bfloat16*>(state_in.data);
    auto* final_state   = static_cast<__nv_bfloat16*>(state_out.data);
    // A one-column split still releases the recurrence, but has no other time
    // stripe to share its three history rows with.
    if (T == 1 && C >= 2048) {
        constexpr int threads = 128;
        causal_conv1d_short_kernel<1><<<grid_for(C, threads, "one-token"), threads, 0, stream>>>(
            src, w, initial, final_state, out, C, release);
        return;
    }
    if (T == 2 && C >= 2048) {
        constexpr int threads = 64;
        causal_conv1d_short_kernel<2><<<grid_for(C, threads, "two-token"), threads, 0, stream>>>(
            src, w, initial, final_state, out, C, release);
        return;
    }
    const dim3 block(kCausalConvChannelTile, static_cast<unsigned>(T));
    const int grid = grid_for(C, kCausalConvChannelTile, "small-T");
    causal_conv1d_smallt_kernel<<<grid, block, 0, stream>>>(src, w, initial, final_state, out, C, T,
                                                            release);
}

template <class Output, bool Full = false, bool Release = false>
bool launch_prefill_stripes(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                            Tensor& state_out, Output out, cudaStream_t stream) {
    constexpr int block = Release ? 64 : 128;
    const int pairs     = x.ne[0] / 2;
    const int tokens    = x.ne[1];
    if (tokens < 4 || tokens > 4 * kMaxGridYZ) return false;
    const dim3 grid(div_up(pairs, block), div_up(tokens, 4));
    causal_conv1d_stripe_kernel<Output, Full, Release><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(x.data), static_cast<const __nv_bfloat162*>(weight.data),
        static_cast<const __nv_bfloat162*>(state_in.data),
        static_cast<__nv_bfloat162*>(state_out.data), out, pairs, tokens);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace

void causal_conv1d_prefill_launch(const Tensor& x, const Tensor& weight,
                                  const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& out,
                                  cudaStream_t stream) {
    constexpr int kOutputBlock  = 256;
    constexpr int kChannelBlock = 256;
    constexpr int kPairBlock    = 256;
    const std::int32_t C        = x.ne[0];
    const std::int32_t T        = x.ne[1];
    const auto x_addr           = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr           = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto in_addr          = reinterpret_cast<std::uintptr_t>(conv_state_in.data);
    const auto out_state_addr   = reinterpret_cast<std::uintptr_t>(conv_state_out.data);
    const auto out_addr         = reinterpret_cast<std::uintptr_t>(out.data);

    if (((x_addr | w_addr | in_addr | out_state_addr | out_addr) & (alignof(__nv_bfloat162) - 1)) ==
            0 &&
        (C & 1) == 0) {
        const CausalConvContiguousOutput<__nv_bfloat162> out_map{
            reinterpret_cast<__nv_bfloat162*>(out.data), C / 2};
        if (launch_prefill_stripes(x, weight, conv_state_in, conv_state_out, out_map, stream))
            return;
        causal_conv1d_prefill_pairs_kernel<<<prefill_output_grid_for(C / 2, T, kPairBlock),
                                             kPairBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data), out_map, C, T);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const CausalConvContiguousOutput<__nv_bfloat16> out_map{
            static_cast<__nv_bfloat16*>(out.data), C};
        causal_conv1d_prefill_kernel<<<prefill_output_grid_for(C, T, kOutputBlock), kOutputBlock, 0,
                                       stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data), out_map, C, T);
        CUDA_CHECK(cudaGetLastError());
    }

    causal_conv1d_prefill_state_kernel<<<grid_for(C, kChannelBlock, "prefill state"), kChannelBlock,
                                         0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data), C, T);
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_smallt_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    const CausalConvContiguousOutput<__nv_bfloat16> out_map{static_cast<__nv_bfloat16*>(out.data),
                                                            C};
    launch_short(x, weight, conv_state_in, conv_state_out, out_map, C, T, false, stream);
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_smallt_split_launch(const Tensor& x, const Tensor& weight,
                                       const Tensor& conv_state_in, Tensor& conv_state_out,
                                       Tensor& out0, Tensor& out1, Tensor& out2,
                                       cudaStream_t stream) {
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    if (out0.ne[0] + out1.ne[0] + out2.ne[0] != C) {
        throw std::invalid_argument("causal_conv1d: split geometry does not cover the channels");
    }
    // Beyond 24 columns a block of one warp per token can no longer
    // co-reside with another on a 48-warp SM. Split time as for prefill.
    // The wrapper has checked pair alignment and all three boundaries.
    // Keep the barrier path for up to two waves of channel tiles.
    // With so few blocks, narrow strips cannot amortize their extra reads.
    if (T > 24 && C >= 4096 &&
        grid_for(C, kCausalConvChannelTile, "small-T") > device_class().wave(2)) {
        CausalConvSplitOutputRuntime<__nv_bfloat162> packed{
            reinterpret_cast<__nv_bfloat162*>(out0.data),
            reinterpret_cast<__nv_bfloat162*>(out1.data),
            reinterpret_cast<__nv_bfloat162*>(out2.data),
            out0.ne[0] / 2,
            out1.ne[0] / 2,
            out2.ne[0] / 2};
        if (T % 4 == 0) {
            if (launch_prefill_stripes<decltype(packed), true, true>(
                    x, weight, conv_state_in, conv_state_out, packed, stream))
                return;
        } else if (launch_prefill_stripes<decltype(packed), false, true>(
                       x, weight, conv_state_in, conv_state_out, packed, stream))
            return;
    }
    const CausalConvSplitOutputRuntime<__nv_bfloat16> out_map{
        static_cast<__nv_bfloat16*>(out0.data), static_cast<__nv_bfloat16*>(out1.data),
        static_cast<__nv_bfloat16*>(out2.data), out0.ne[0], out1.ne[0], out2.ne[0]};
    launch_short(x, weight, conv_state_in, conv_state_out, out_map, C, T, true, stream);
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_prefill_split_launch(const Tensor& x, const Tensor& weight,
                                        const Tensor& conv_state_in, Tensor& conv_state_out,
                                        Tensor& out0, Tensor& out1, Tensor& out2,
                                        cudaStream_t stream) {
    constexpr int kChannelBlock = 256;
    constexpr int kPairBlock    = 256;
    const std::int32_t C        = x.ne[0];
    const std::int32_t T        = x.ne[1];
    if (out0.ne[0] + out1.ne[0] + out2.ne[0] != C || (out0.ne[0] % 2) != 0 ||
        (out1.ne[0] % 2) != 0 || (out2.ne[0] % 2) != 0) {
        throw std::invalid_argument("causal_conv1d: split needs three even row counts covering C");
    }
    const CausalConvSplitOutputRuntime<__nv_bfloat162> out_map{
        reinterpret_cast<__nv_bfloat162*>(out0.data), reinterpret_cast<__nv_bfloat162*>(out1.data),
        reinterpret_cast<__nv_bfloat162*>(out2.data), out0.ne[0] / 2, out1.ne[0] / 2,
        out2.ne[0] / 2};
    if (T % 4 == 0) {
        if (launch_prefill_stripes<CausalConvSplitOutputRuntime<__nv_bfloat162>, true>(
                x, weight, conv_state_in, conv_state_out, out_map, stream))
            return;
    } else if (launch_prefill_stripes(x, weight, conv_state_in, conv_state_out, out_map, stream)) {
        return;
    }
    causal_conv1d_prefill_pairs_kernel<<<prefill_output_grid_for(C / 2, T, kPairBlock), kPairBlock,
                                         0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data), out_map, C, T);
    CUDA_CHECK(cudaGetLastError());

    causal_conv1d_prefill_state_kernel<<<grid_for(C, kChannelBlock, "prefill state"), kChannelBlock,
                                         0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data), C, T);
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_decode_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const std::int32_t C = x.ne[0];

    if (conv_state_in.data == conv_state_out.data) {
        causal_conv1d_decode_kernel<<<grid_for(C, kBlock, "decode"), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(out.data),
            C);
    } else {
        causal_conv1d_decode_distinct_kernel<<<grid_for(C, kBlock, "distinct decode"), kBlock, 0,
                                               stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data),
            static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(out.data),
            C);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Masked>
void launch_batched_sequence_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                      const Tensor& valid_columns,
                                      const Tensor& initial_state_slots,
                                      const Tensor& snapshot_base_slots, Tensor& out,
                                      std::int64_t slot_stride, cudaStream_t stream) {
    const std::int32_t C     = x.ne[0];
    const std::int32_t width = x.ne[1];
    const std::int32_t batch = x.ne[2];
    const int block          = width == 1 ? 256 : 32;
    const dim3 grid(grid_for(C, block, "batched sequence snapshot"),
                    static_cast<unsigned int>(batch));
    causal_conv1d_batched_sequence_snapshot_kernel<Masked><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(out.data), C, width, slot_stride);
}

template <bool Masked>
void launch_batched_smallt_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                    const Tensor& valid_columns, const Tensor& initial_state_slots,
                                    const Tensor& snapshot_base_slots, Tensor& out,
                                    std::int64_t slot_stride, cudaStream_t stream) {
    const std::int32_t C     = x.ne[0];
    const std::int32_t width = x.ne[1];
    const std::int32_t batch = x.ne[2];
    const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(width));
    const dim3 grid(grid_for(C, kCausalConvChannelTile, "batched small-T snapshot"),
                    static_cast<unsigned int>(batch));
    causal_conv1d_batched_snapshot_smallt_kernel<Masked><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(out.data), C, width, slot_stride);
}

void causal_conv1d_snapshot_launch(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                   const Tensor& valid_columns, const Tensor& initial_state_slots,
                                   const Tensor& snapshot_base_slots, Tensor& out,
                                   cudaStream_t stream) {
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    const std::int32_t B = x.ne[2];
    const std::int64_t slot_stride =
        static_cast<std::int64_t>(conv_states.ne[0]) * static_cast<std::int64_t>(conv_states.ne[1]);

    if (B == 1 && valid_columns.data == nullptr && T == 1) {
        constexpr int kBlock = 256;
        causal_conv1d_snapshot_decode_kernel<<<grid_for(C, kBlock, "snapshot decode"), kBlock, 0,
                                               stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, slot_stride);
    } else if (B == 1 && valid_columns.data == nullptr && T <= kCausalConvParallelMaxTokens) {
        const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(T));
        const int grid = grid_for(C, kCausalConvChannelTile, "small-T snapshot");
        causal_conv1d_snapshot_smallt_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, T, slot_stride);
    } else if (B == 1 && valid_columns.data == nullptr) {
        constexpr int kBlock = 32;
        causal_conv1d_sequence_snapshot_kernel<<<grid_for(C, kBlock, "sequence snapshot"), kBlock,
                                                 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, T, slot_stride);
    } else if (T == 1) {
        if (valid_columns.data == nullptr) {
            launch_batched_sequence_snapshot<false>(x, weight, conv_states, valid_columns,
                                                    initial_state_slots, snapshot_base_slots, out,
                                                    slot_stride, stream);
        } else {
            launch_batched_sequence_snapshot<true>(x, weight, conv_states, valid_columns,
                                                   initial_state_slots, snapshot_base_slots, out,
                                                   slot_stride, stream);
        }
    } else if (T <= kCausalConvParallelMaxTokens) {
        if (valid_columns.data == nullptr) {
            launch_batched_smallt_snapshot<false>(x, weight, conv_states, valid_columns,
                                                  initial_state_slots, snapshot_base_slots, out,
                                                  slot_stride, stream);
        } else {
            launch_batched_smallt_snapshot<true>(x, weight, conv_states, valid_columns,
                                                 initial_state_slots, snapshot_base_slots, out,
                                                 slot_stride, stream);
        }
    } else if (valid_columns.data == nullptr) {
        launch_batched_sequence_snapshot<false>(x, weight, conv_states, valid_columns,
                                                initial_state_slots, snapshot_base_slots, out,
                                                slot_stride, stream);
    } else {
        launch_batched_sequence_snapshot<true>(x, weight, conv_states, valid_columns,
                                               initial_state_slots, snapshot_base_slots, out,
                                               slot_stride, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_histories_launch(const Tensor& x, const Tensor& weight,
                                    const CausalConvHistoryRows& prompts, Tensor& q, Tensor& k,
                                    Tensor& v, cudaStream_t stream) {
    CausalConvHistoryGrid grid{};
    int at = 0, max_length = 0;
    for (int i = 0; i < prompts.count; i++) {
        const auto& row = prompts.rows[i];
        auto& r         = grid.prompts[i];
        r.begin         = at;
        r.source        = static_cast<const __nv_bfloat16*>(row.input.data);
        r.count         = row.count;
        for (int j = 0; j < row.count; j++) {
            at += row.lengths[j];
            r.end[j]       = at - r.begin;
            r.snapshots[j] = static_cast<__nv_bfloat16*>(row.snapshots[j].data);
        }
        max_length = std::max(max_length, at - r.begin);
    }
    const CausalConvSplitOutputRuntime<__nv_bfloat16> out{static_cast<__nv_bfloat16*>(q.data),
                                                          static_cast<__nv_bfloat16*>(k.data),
                                                          static_cast<__nv_bfloat16*>(v.data),
                                                          2048,
                                                          2048,
                                                          4096};
    causal_conv1d_history_kernel<<<dim3(8192 / 128, prompts.count, (max_length + 7) / 8), 128, 0,
                                   stream>>>(static_cast<const __nv_bfloat16*>(x.data),
                                             static_cast<const __nv_bfloat16*>(weight.data), grid,
                                             out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
