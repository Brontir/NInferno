#pragma once

#include "core/device.h"
#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_operands.h"
#include "ops/softmax_attention/common/causal_partition.h"
#include <math_constants.h>

namespace ninferno::ops::detail {

// Prefill has many output rows and at most eight KV partitions. A warp owns
// the complete D256 row, including K8V4's inverse rotation in FP32.
template <class G, bool InverseRotation, bool Packed = false>
__launch_bounds__(256) __global__
    void causal_tiled_merge_kernel(CausalPartialView partial, const std::int32_t* positions,
                                   const std::int32_t* valid_columns, int width,
                                   CausalKvPartition partition, __nv_bfloat16* out) {
    const int lane  = threadIdx.x & 31;
    const int row   = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int head  = row % G::QHeads;
    const int token = row / G::QHeads;
    if (token >= width) return;
    if (valid_columns && token >= valid_columns[0]) {
#pragma unroll
        for (int d = lane; d < 256; d += 32)
            causal_store_output(out + causal_q_index<G>(head, d, token), 0.0F);
        return;
    }
    const int splits        = partition.active(positions[width - 1] + 1);
    const auto stat         = causal_stat_index<G>(head, token, lane, width);
    if constexpr (Packed) {
        static_assert(InverseRotation);
        // As in the natural merge, fetch the two statistic planes alongside positions.
        // The live count discards stale entries inside the reserved capacity.
        const float raw_m       = lane < partition.capacity ? partial.maximum[stat] : -CUDART_INF_F;
        const float raw_l       = lane < partition.capacity ? partial.sum[stat] : 0.0F;
        const float m           = lane < splits ? raw_m : -CUDART_INF_F;
        const float l           = lane < splits ? raw_l : 0.f;
        const float maximum     = warp_max(m);
        const float weight      = l > 0.0F ? expf(m - maximum) : 0.0F;
        const float denominator = warp_sum(l * weight);
        // A lane takes four consecutive columns in each half of the row.
        // The accumulator comes from the aligned FP32 workspace. Keep the scalar fallback for a
        // view with an offset.
        float values[8]{};
#pragma unroll 2
        for (int split = 0; split < splits; ++split) {
            const float w     = __shfl_sync(0xffffffffU, weight, split);
            const auto offset = causal_partial_index<G>(head, lane * 4, token, split, width);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float4 v = load_vec<float4>(partial.acc + offset + half * 128);
                values[4 * half] += v.x * w;
                values[4 * half + 1] += v.y * w;
                values[4 * half + 2] += v.z * w;
                values[4 * half + 3] += v.w * w;
            }
        }
        const float inverse = denominator > 0.0F ? __frcp_rn(denominator) : 0.0F;
#pragma unroll
        for (float& v : values) v *= inverse;
        {
            // Maintain the exact butterfly order for bits 0..7 of the column.
            // Bits 0 and 1 belong to the vector, bits 2..6 to the lane, bit 7 to the half.
#pragma unroll
            for (int span = 1; span <= 2; span *= 2) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (i & span) continue;
                    float lo = values[i], hi = values[i + span];
                    values[i]        = __fadd_rn(lo, hi);
                    values[i + span] = __fsub_rn(lo, hi);
                }
            }
            hadamard_d32_columns_inplace(values, lane);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float lo = values[i], hi = values[i + 4];
                values[i]     = __fmul_rn(__fadd_rn(lo, hi), 0x1p-4f);
                values[i + 4] = __fmul_rn(__fsub_rn(lo, hi), 0x1p-4f);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
            auto* dst = out + causal_q_index<G>(head, lane * 4 + i * 32, token);
            if ((reinterpret_cast<std::uintptr_t>(out) & 7U) == 0) {
                store_vec(reinterpret_cast<uint2*>(dst),
                          make_uint2(pack_bf16x2(values[i], values[i + 1]),
                                     pack_bf16x2(values[i + 2], values[i + 3])));
            } else {
#pragma unroll
                for (int j = 0; j < 4; j++) causal_store_output(dst + j, values[i + j]);
            }
        }
    } else {
        const float m           = lane < splits ? partial.maximum[stat] : -CUDART_INF_F;
        const float l           = lane < splits ? partial.sum[stat] : 0.0F;
        const float maximum     = warp_max(m);
        const float weight      = l > 0.0F ? expf(m - maximum) : 0.0F;
        const float denominator = warp_sum(l * weight);
        float values[8]{};
        for (int split = 0; split < splits; ++split) {
            const float w     = __shfl_sync(0xffffffffU, weight, split);
            const auto offset = causal_partial_index<G>(head, lane, token, split, width);
#pragma unroll
            for (int i = 0; i < 8; ++i) values[i] += partial.acc[offset + i * 32] * w;
        }
        const float inverse = denominator > 0.0F ? __frcp_rn(denominator) : 0.0F;
#pragma unroll
        for (float& value : values) value *= inverse;
        if constexpr (InverseRotation) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            causal_store_output(out + causal_q_index<G>(head, lane + i * 32, token), values[i]);
    }
}

template <class G, bool InverseRotation>
void launch_causal_tiled_merge(const CausalAttentionOperands& p, const std::int32_t* valid_columns,
                               CausalKvPartition partition, CausalPartialView partial,
                               cudaStream_t stream) {
    // Eight 1 KiB partials per row at most. Keep larger streaming grids on
    // the scalar path, as well as FP8, which does not invert a rotation.
    if constexpr (InverseRotation) {
        if (p.width <= 4096 / G::QHeads) {
            causal_tiled_merge_kernel<G, true, true>
                <<<div_up(p.width * G::QHeads, 8), 256, 0, stream>>>(
                    partial, p.positions, valid_columns, p.width, partition, p.out);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    causal_tiled_merge_kernel<G, InverseRotation>
        <<<div_up(p.width * G::QHeads, 8), 256, 0, stream>>>(partial, p.positions, valid_columns,
                                                             p.width, partition, p.out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
