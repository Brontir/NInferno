#pragma once

// A call as the wide tile reads it (generic_wide.cuh Args): its weight rows and its outputs.

#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_wide.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::wide {

// Gated is SwiGLU, whose grid rows are eight of the gate, then the same eight of the up factor.
template <bool Gated>
struct CallArgs : GemmArgs {
    int add_residual = 0; // AddResidual, else Store (Gated: neither)

    // The weight row behind grid row r. The rows past the last repeat it: summed, never stored.
    __device__ __forceinline__ int row(int r) const {
        if constexpr (Gated) {
            return row_begin + min((r >> 4) * 8 + (r & 7), rows - 1) +
                   ((r & 8) != 0 ? up_offset : 0);
        } else {
            return row_begin + min(r, rows - 1);
        }
    }

    // The outputs of a warp. A lane has the sums of rows q and q + 8 of either sixteen for tokens
    // 2c and 2c + 1 of each eight; through shared memory it gets those of eight rows that follow
    // one another, for the same two tokens (Gated: for one of them, both factors), and writes them.
    template <int Eights>
    __device__ __forceinline__ void store(int grid_row, int token0, const Sums<Eights>& sums,
                                          const float* scales, int warp, int lane) const {
        // Run (eight rows r, tokens 2c and 2c + 1 of eight e) is lane 8r + 2c + e's.
        const auto run_of      = [](int r, int c, int e) { return 8 * r + 2 * c + e; };
        constexpr int kWritten = Gated ? 1 : 2;                 // tokens of a run a lane writes
        const int eight        = Gated ? lane >> 4 : lane >> 3; // of the output's rows
        const int e            = Gated ? (lane >> 3) & 1 : lane & 1;
        const int c            = Gated ? (lane >> 1) & 3 : (lane >> 1) & 3;
        const int odd          = Gated ? lane & 1 : 0;
        const int first        = (Gated ? grid_row / 2 : grid_row) + 8 * eight;
        const Place place      = place_of(first);
        const int column       = 8 * e + 2 * c + odd; // of sixteen tokens
        // The runs that are not eight values together, on sixteen bytes, for the end: in memory.
        const bool apart = first + 8 > rows || place_of(first + 7).segment != place.segment ||
                           !aligned(place.at) || place.ld % 8 != 0;
        float stack[Eights / 2 * kWritten * 8];
        float* later = stack;
        asm volatile("" : "+l"(later));

        auto* const words = reinterpret_cast<unsigned*>(wide_smem) + warp * kWideWarpWords;
        auto* const units = reinterpret_cast<float*>(words) + 32 * 8;
#pragma unroll
        for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
            for (int i = 0; i < 2; ++i) units[16 * f + 8 * i + (lane >> 2)] = sums.unit[f][i];
        }
        // What the lane needs of its tokens, asked for at once: one wait.
        float by[Eights / 2][kWritten];
        uint4 before[Eights / 2][kWritten] = {};
#pragma unroll
        for (int n = 0; n < Eights / 2; ++n) {
#pragma unroll
            for (int j = 0; j < kWritten; ++j) {
                const int token = token0 + 16 * n + column + j;
                by[n][j]        = scales[min(token, tokens - 1)];
                if (!Gated && add_residual != 0 && !apart && token < tokens) {
                    before[n][j] = *reinterpret_cast<const uint4*>(place.at + token * place.ld);
                }
            }
        }
        __syncwarp();
        float unit[Gated ? 2 : 1][8];
        load_run(units + (Gated ? 16 * eight : 8 * eight), unit[0]);
        if constexpr (Gated) load_run(units + 16 * eight + 8, unit[1]);
#pragma unroll
        for (int n = 0; n < Eights / 2; ++n) {
            __syncwarp();
#pragma unroll
            for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        words[8 * run_of(2 * f + i, lane & 3, t) + (lane >> 2)] =
                            sums.at[f][2 * n + t][i];
                    }
                }
            }
            __syncwarp();
            if (token0 + 16 * n + column >= tokens) continue;
            unsigned pairs[Gated ? 2 : 1][8];
            load_run(words + 8 * run_of(Gated ? 2 * eight : eight, c, e), pairs[0]);
            if constexpr (Gated) load_run(words + 8 * run_of(2 * eight + 1, c, e), pairs[1]);
#pragma unroll
            for (int j = 0; j < kWritten; ++j) {
                const int token = token0 + 16 * n + column + j;
                if (token >= tokens) break;
                const auto value = [&](int factor, int r) {
                    const float2 two = __half22float2(half2_of(pairs[factor][r]));
                    return ((Gated ? odd : j) == 0 ? two.x : two.y) * unit[factor][r] * by[n][j];
                };
                float run[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if constexpr (Gated) {
                        run[r] = generic_gate(*this, value(0, r)) * value(1, r);
                    } else {
                        run[r] = value(0, r);
                    }
                }
                if (__builtin_expect(apart, 0)) {
                    auto* const to = reinterpret_cast<uint4*>(later + 8 * (kWritten * n + j));
                    to[0]          = reinterpret_cast<const uint4*>(run)[0];
                    to[1]          = reinterpret_cast<const uint4*>(run)[1];
                } else {
                    write(run, before[n][j], place.at + token * place.ld);
                }
            }
        }
        if (!apart) return;
        for (int n = 0; n < Eights / 2 * kWritten; ++n) {
            const int token = token0 + 16 * (n / kWritten) + column + n % kWritten;
            for (int r = 0; r < 8 && first + r < rows && token < tokens; ++r) {
                const Place one         = place_of(first + r);
                __nv_bfloat16* const at = one.at + token * one.ld;
                *at                     = __float2bfloat16_rn(finished(later[8 * n + r], *at));
            }
        }
    }

private:
    struct Place {
        __nv_bfloat16* at; // of token 0
        std::int64_t ld;
        int segment;
    };

    // Where output row l lies.
    __device__ __forceinline__ Place place_of(int l) const {
        int s = 0;
#pragma unroll
        for (int i = 0; i < kMaxSegments - 1; ++i) {
            s += i + 1 < segments && l >= segment_end[i] ? 1 : 0;
        }
        return {static_cast<__nv_bfloat16*>(out[s]) + l - (s == 0 ? 0 : segment_end[s - 1]), ld[s],
                s};
    }

    template <class T>
    __device__ __forceinline__ static void load_run(const T* from, T (&to)[8]) {
        static_assert(sizeof(T) == 4);
        const auto* const at                = reinterpret_cast<const uint4*>(from);
        *reinterpret_cast<uint4*>(to)       = at[0];
        *(reinterpret_cast<uint4*>(to) + 1) = at[1];
    }

    __device__ __forceinline__ static bool aligned(const __nv_bfloat16* p) {
        return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0;
    }

    // What the epilogue makes of a sum, before its one rounding.
    __device__ __forceinline__ float finished(float value, __nv_bfloat16 before) const {
        if constexpr (!Gated) {
            if (add_residual != 0) return __fadd_rn(value, __bfloat162float(before));
            if (relu2 != 0) {
                const float r = fmaxf(value, 0.0F);
                return r * r;
            }
        }
        return value;
    }

    // Eight rows of a token that lie together, on sixteen bytes.
    __device__ __forceinline__ void write(const float (&run)[8], uint4 before,
                                          __nv_bfloat16* to) const {
        const auto* const old = reinterpret_cast<const __nv_bfloat162*>(&before);
        uint4 out;
        auto* const pair = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pair[i] = __floats2bfloat162_rn(finished(run[2 * i], old[i].x),
                                            finished(run[2 * i + 1], old[i].y));
        }
        *reinterpret_cast<uint4*>(to) = out;
    }
};

} // namespace ninferno::ops::detail::generic::wide
