#pragma once

#include "core/device.h"
#include "core/device_class.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/q5/q5_operands.h"
#include "ops/linear/q5/q5_a16_mma.cuh"
#include "ops/linear/q5/q5_instances.cuh"

#include <type_traits>

namespace ninferno::ops::detail {

template <class Schedule, class Output, class Epilogue = LinearIdentityEpilogue>
void launch_q5_a16_mma_tiles(const Q5LinearOperands& operands, Output output, Epilogue epilogue,
                             cudaStream_t stream) {
    if (operands.k % 8 != 0) throw std::invalid_argument("Q5 MMA requires K aligned to 8");
    if (operands.padded_k % Schedule::kBlockK != 0) {
        throw std::invalid_argument("Q5 MMA padded K must contain complete K tiles");
    }
    for_each_token_slice(operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(div_up(operands.rows, Schedule::kBlockRows)),
                        static_cast<unsigned>(div_up(count, Schedule::kBlockTokens)));
        const auto* x   = operands.x + static_cast<std::int64_t>(offset) * operands.k;
        const bool full = operands.rows % Schedule::kBlockRows == 0 &&
                          count % Schedule::kBlockTokens == 0 && operands.k == operands.padded_k &&
                          operands.k % Schedule::kBlockK == 0;
        if (full) {
            q5_a16_mma_kernel<Schedule, true><<<grid, Schedule::kThreads, 0, stream>>>(
                x, operands.codes, operands.high, operands.scales, output, epilogue, operands.rows,
                operands.k, count, operands.padded_k, offset);
        } else {
            q5_a16_mma_kernel<Schedule, false><<<grid, Schedule::kThreads, 0, stream>>>(
                x, operands.codes, operands.high, operands.scales, output, epilogue, operands.rows,
                operands.k, count, operands.padded_k, offset);
        }
        CUDA_CHECK(cudaGetLastError());
    });
}

template <class Schedule, class Output, class Epilogue = LinearIdentityEpilogue>
void launch_q5_a16_mma(const Q5LinearOperands& p, Output output, Epilogue epilogue,
                       cudaStream_t stream) {
    validate_q5_operands(p);
    constexpr bool narrow = std::is_same_v<Schedule, q5_instances::MmaR32T32K128S2A2>;
    if constexpr (narrow || std::is_same_v<Schedule, q5_instances::MmaR32T128>) {
        // Panels use complete weight rows and eight contiguous FP16 scales.
        // Partial token tiles still mask activation loads and output stores.
        const bool in_band =
            narrow ? (p.tokens > 64 && p.tokens <= 96) : (p.tokens > 160 && p.tokens <= 192);
        if (in_band && p.k == p.padded_k && p.k % 512 == 0 && p.rows % 64 == 0 &&
            aligned_to(p.scales, 16)) {
            const auto& device = device_class();
            if (device.features.mma_bf16_native && device.sms > 0) {
                if constexpr (narrow) {
                    return launch_q5_a16_mma_tiles<q5_instances::PanelR32T32>(p, output, epilogue,
                                                                              stream);
                } else {
                    // Both layouts schedule 192 columns. Use the larger CTA only
                    // when two columns of tiles save a wave over three.
                    const auto waves = [&](int columns) {
                        const std::int64_t blocks = (p.rows / 64) * div_up(p.tokens, columns);
                        return div_up(blocks, device.wave(2));
                    };
                    if (waves(96) < waves(64)) {
                        return launch_q5_a16_mma_tiles<q5_instances::PanelR64T96>(p, output,
                                                                                  epilogue, stream);
                    }
                    return launch_q5_a16_mma_tiles<q5_instances::PanelR64T64>(p, output, epilogue,
                                                                              stream);
                }
            }
        }
    }
    launch_q5_a16_mma_tiles<Schedule>(p, output, epilogue, stream);
}

} // namespace ninferno::ops::detail
