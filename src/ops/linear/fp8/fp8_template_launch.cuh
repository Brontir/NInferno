#pragma once

#include "core/device.h"
#include "core/device_class.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/fp8/fp8_a16_gemv.cuh"
#include "ops/linear/fp8/fp8_a16_simt.cuh"
#include "ops/linear/fp8/fp8_a16_mma.cuh"
#include "ops/linear/fp8/fp8_a16_sliced_k_mma.cuh"
#include "ops/linear/fp8/fp8_a8_mma.cuh"
#include "ops/linear/fp8/fp8_a8_tma_mma.cuh"

namespace ninferno::ops::detail {
// Each launcher has a kernel for either word of a row's multiplier, BF16 or FP32: the kernels read
// it once a row, behind the K loop, and differ in nothing else.
template <class Schedule, class Scale, class Output, class Epilogue, class Rows>
void launch_fp8_a16_gemv_typed(const Fp8A16Operands<Scale>& p, Output output, Epilogue epilogue,
                               cudaStream_t stream, Rows rows) {
    validate_fp8_operands<Schedule>(p);
    if (p.tokens != 1 || p.rows % Schedule::kBlockRows || p.k % (32 * Schedule::kValuesPerLane))
        throw std::invalid_argument("FP8 GEMV requires T=1 and complete row/K tiles");
    // Where the device has PDL the kernel streams its first codes under the previous kernel.
    CUDA_CHECK(
        pdl::launch({dim3(p.rows / Schedule::kBlockRows), dim3(Schedule::kThreads), 0, stream},
                    device_class().features.pdl, false,
                    fp8_a16_gemv_kernel<Schedule, Output, Epilogue, Rows, Scale>, p.x, p.codes,
                    p.scales, output, epilogue, rows, p.rows, p.k));
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_gemv(const Fp8A16Call& call, Output output, Epilogue epilogue,
                         cudaStream_t stream, Rows rows = {}) {
    with_fp8_scales(call, [&](const auto& p) {
        launch_fp8_a16_gemv_typed<Schedule>(p, output, epilogue, stream, rows);
    });
}

template <class Schedule, class Scale, class Output, class Epilogue, class Rows>
void launch_fp8_a16_simt_typed(const Fp8A16Operands<Scale>& p, Output output, Epilogue epilogue,
                               cudaStream_t stream, Rows rows) {
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % (32 * Schedule::kValuesPerLane) ||
        (Schedule::kTokenCapacity && p.tokens > Schedule::kTokenCapacity) ||
        (Schedule::kExactTokens && p.tokens != Schedule::kTokenCapacity))
        throw std::invalid_argument(
            "FP8 SIMT requires complete row/K tiles and matching token capacity");
    if constexpr (requires { Epilogue::kRowTokens; }) {
        if (p.tokens != Epilogue::kRowTokens)
            throw std::invalid_argument("FP8 row epilogue requires its complete token interval");
    }
    const int capacity = Schedule::kTokenCapacity ? Schedule::kTokenCapacity : p.tokens;
    const int blocks   = p.rows / Schedule::kBlockRows * div_up(capacity, Schedule::kBlockTokens);
    fp8_a16_simt_kernel<Schedule>
        <<<blocks, Schedule::kThreads, 0, stream>>>(p, output, epilogue, rows);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_simt(const Fp8A16Call& call, Output output, Epilogue epilogue,
                         cudaStream_t stream, Rows rows = {}) {
    with_fp8_scales(call, [&](const auto& p) {
        launch_fp8_a16_simt_typed<Schedule>(p, output, epilogue, stream, rows);
    });
}

template <class Schedule, class Scale, class Output, class Epilogue, class Rows>
void launch_fp8_a16_mma_typed(const Fp8A16Operands<Scale>& p, Output output, Epilogue epilogue,
                              cudaStream_t stream, Rows rows) {
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK)
        throw std::invalid_argument("FP8 A16 MMA requires complete row/K tiles");
    for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows, div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool Full>() {
            static constexpr auto kernel =
                fp8_a16_mma_kernel<Schedule, Full, Output, Epilogue, Rows, Scale>;
            const int bytes =
                fp8_prepare_shared<fp8_mma_shared_bytes<Schedule, Epilogue>, kernel, true>();
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
                p.x, p.codes, p.scales, output, epilogue, rows, p.rows, p.k, offset, count);
            CUDA_CHECK(cudaGetLastError());
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_mma(const Fp8A16Call& call, Output output, Epilogue epilogue,
                        cudaStream_t stream, Rows rows = {}) {
    with_fp8_scales(call, [&](const auto& p) {
        launch_fp8_a16_mma_typed<Schedule>(p, output, epilogue, stream, rows);
    });
}

// Whether a two-stage tile over the build's shared memory fits single-staged (a schedule without a
// staging depth, a GEMV one, has no single-staged form).
template <class Schedule>
constexpr bool fp8_single_stage_fallback() {
    if constexpr (!Schedule::kFitsSharedLimit && Schedule::kStages == 2)
        return Schedule::template with_stages<1>::kFitsSharedLimit;
    else
        return false;
}

template <class Schedule, class Scale, class Output, class Epilogue, class Rows>
void launch_fp8_a16_sliced_k_mma_typed(const Fp8A16Operands<Scale>& p, Output output,
                                       Epilogue epilogue, cudaStream_t stream, Rows rows) {
    // NINFERNO-SPECIAL(arch:sm75): a two-stage tile over the build's shared memory (Turing's 64
    // KiB) runs single-staged where that fits: the same K split and sum order for every column.
    if constexpr (fp8_single_stage_fallback<Schedule>()) {
        launch_fp8_a16_sliced_k_mma_typed<typename Schedule::template with_stages<1>>(
            p, output, epilogue, stream, rows);
    } else {
        validate_fp8_operands<Schedule>(p);
        constexpr int capacity =
            Schedule::kTokenCapacity ? Schedule::kTokenCapacity : Schedule::kBlockTokens;
        static_assert(capacity > 0 && capacity <= Schedule::kBlockTokens);
        if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
            (Schedule::kExactTokens && p.tokens != capacity))
            throw std::invalid_argument(
                "FP8 sliced-K requires complete row/K tiles and matching tokens");
        static constexpr auto kernel =
            fp8_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Rows, Scale>;
        const int bytes = fp8_prepare_shared<Schedule::kSharedBytes, kernel>();
        for_each_token_slice(p.tokens, capacity, [&](int offset, int count) {
            const dim3 grid(p.rows / Schedule::kBlockRows, div_up(count, capacity));
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(p, output, epilogue, rows, offset);
            CUDA_CHECK(cudaGetLastError());
        });
    }
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a16_sliced_k_mma(const Fp8A16Call& call, Output output, Epilogue epilogue,
                                 cudaStream_t stream, Rows rows = {}) {
    with_fp8_scales(call, [&](const auto& p) {
        launch_fp8_a16_sliced_k_mma_typed<Schedule>(p, output, epilogue, stream, rows);
    });
}

template <class Schedule, class Scale, class Output, class Epilogue, class Rows>
void launch_fp8_a8_mma_typed(const Fp8A8Operands<Scale>& p, Output output, Epilogue epilogue,
                             cudaStream_t stream, Rows rows) {
    // A tile over the build's shared memory is a build without the E4M3 mma (sm_75's 64 KiB), where
    // no route admits FP8 A8: refused without instantiating its kernel.
    if constexpr (fp8_mma_shared_bytes<Schedule, Epilogue> > kMaxSharedBytesPerBlock) {
        throw std::invalid_argument("FP8 A8: schedule exceeds this build's shared memory");
    } else {
        validate_fp8_operands<Schedule>(p);
        if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
            p.k / Schedule::kBlockK < Schedule::kStages)
            throw std::invalid_argument(
                "FP8 A8 MMA requires complete row/K tiles and enough K stages");
        for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const int blocks =
                p.rows / Schedule::kBlockRows * div_up(count, Schedule::kBlockTokens);
            const auto launch = [&]<bool Full>() {
                static constexpr auto kernel =
                    fp8_a8_mma_kernel<Schedule, Full, Epilogue, Output, Rows, Scale>;
                const int bytes =
                    fp8_prepare_shared<fp8_mma_shared_bytes<Schedule, Epilogue>, kernel>();
                kernel<<<blocks, Schedule::kThreads, bytes, stream>>>(p, output, epilogue, rows,
                                                                      offset, count);
                CUDA_CHECK(cudaGetLastError());
            };
            if (count % Schedule::kBlockTokens == 0)
                launch.template operator()<true>();
            else
                launch.template operator()<false>();
        });
    }
}

template <class Schedule, class Output, class Epilogue, class Rows = Fp8IdentityRows>
void launch_fp8_a8_mma(const Fp8A8Call& call, Output output, Epilogue epilogue, cudaStream_t stream,
                       Rows rows = {}) {
    with_fp8_scales(call, [&](const auto& p) {
        launch_fp8_a8_mma_typed<Schedule>(p, output, epilogue, stream, rows);
    });
}

// The rows of an RTX 40's block of 128 tokens: 256, or 128 where its whole waves end sooner. A CTA
// fills an SM either way. One of 256 rows takes 1.83 times as long: it multiplies twice as much and
// reads half again as much. Measured on an RTX 4090, 512 and 1,024 tokens of [20480,5120] and
// [5120,6144] (DECISIONS 471). NINFERNO-SPECIAL(arch:sm89)
inline int fp8_block_rows(int rows, int tokens, int sms) {
    const auto waves = [&](int block) {
        return div_up(rows / block * div_up(tokens, 128), std::max(sms, 1));
    };
    return rows % 256 == 0 && 183 * waves(256) < 100 * waves(128) ? 256 : 128;
}

// A TMA schedule on a device without TMA (sm_89) runs as the cp.async tile it extends, with the
// same static K; a split-K schedule runs its whole K loop there. NINFERNO-SPECIAL(arch:sm89)
template <class Schedule, class Output, class Epilogue, class RowPolicy = Fp8IdentityRows>
void launch_fp8_a8_tma_mma(const Fp8A8Call& call, Output output, Epilogue epilogue,
                           cudaStream_t stream, float* partials = nullptr,
                           RowPolicy row_policy = {}) {
    // A TMA tile over the build's shared memory is a build for a device without TMA.
    if constexpr (Schedule::kFitsSharedLimit) {
        if (device_class().features.tma) {
            with_fp8_scales(call, [&](const auto& p) {
                launch_fp8_a8_tma_mma_native<Schedule>(p, output, epilogue, stream, partials,
                                                       row_policy);
            });
            return;
        }
    }
    using Base = typename Schedule::Base;
    // Only where the rows come one after another: a policy of paired rows lays a block out for the
    // schedule it was made for (linear_swiglu).
    if constexpr (kFp8HalfSteps > 0 && std::is_same_v<RowPolicy, Fp8IdentityRows> &&
                  Base::kBlockTokens == 128 && Base::kBlockK == 128 &&
                  (Base::kBlockRows == 128 || Base::kBlockRows == 256)) {
        const auto launch = [&]<int Rows>() {
            using Tile =
                Fp8A8MmaSchedule<128, Rows, 128, 2, 4, 2, 1, Cache::cg, Cache::cg,
                                 Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
            if constexpr (Schedule::kStaticK > 0)
                launch_fp8_a8_mma<Fp8ScheduleInstance<Tile, Schedule::kStaticK>>(
                    call, output, epilogue, stream, row_policy);
            else
                launch_fp8_a8_mma<Tile>(call, output, epilogue, stream, row_policy);
        };
        if (fp8_block_rows(call.operands.rows, call.operands.tokens, device_class().sms) == 256)
            return launch.template operator()<256>();
        return launch.template operator()<128>();
    }
    if constexpr (Schedule::kStaticK > 0)
        launch_fp8_a8_mma<Fp8ScheduleInstance<Base, Schedule::kStaticK>>(call, output, epilogue,
                                                                         stream, row_policy);
    else
        launch_fp8_a8_mma<Base>(call, output, epilogue, stream, row_policy);
}
} // namespace ninferno::ops::detail
