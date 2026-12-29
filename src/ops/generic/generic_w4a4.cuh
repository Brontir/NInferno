#pragma once

// Generic NVFP4 W4A4: NVFP4 weights of any [N,K] (K % 64 == 0, as the layout requires) against
// activations quantized to NVFP4, on the tile the registered shapes run (nvfp4_a4_tma.cuh). Each
// output is one sum over K in order at either depth of the tile, so a token's bytes do not depend
// on the call's T.

#include "ops/common/memory.cuh"
#include "ops/generic/generic_gemm.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear_swiglu/token_major_mma_epilogue.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail::generic {

// Where local row `row` of a token goes, and the last local row of its segment (store_output's
// rule, apart from it: a change of that function moves the code of every dense kernel).
struct OutputSlot {
    __nv_bfloat16* at;
    int end;
};

__device__ __forceinline__ OutputSlot output_slot(const GemmArgs& a, int row, int token) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < kMaxSegments - 1; ++i) {
        s += (i + 1 < a.segments && row >= a.segment_end[i]) ? 1 : 0;
    }
    const int begin = s == 0 ? 0 : a.segment_end[s - 1];
    return {static_cast<__nv_bfloat16*>(a.out[s]) + static_cast<std::int64_t>(token) * a.ld[s] +
                (row - begin),
            s + 1 < a.segments ? a.segment_end[s] : a.rows};
}

// The value a one-matrix epilogue stores, before its rounding. An explicit round-to-nearest add,
// never contracted with a scaling product in front of it: whether nvcc fuses the two into an FMA
// differs between the full-tile and the predicated instantiations of one kernel, and a token's
// bytes must not depend on its call's width.
__device__ __forceinline__ float add_residual(float value, __nv_bfloat16 residual) {
    return __fadd_rn(value, __bfloat162float(residual));
}

__device__ __forceinline__ float relu2(float value) {
    const float r = fmaxf(value, 0.0F);
    return r * r;
}

// The epilogues of a generic call over the TMA tile (nvfp4_a4_tma.cuh). A tile holds 32768 sums, so
// what a value needs is found once: a row's divisor before its tokens, the activation before the
// tile, where a value goes for eight at a time. The lanes round their sums into shared memory (the
// residuals are read there first), and the threads store the tile.
template <Epilogue E>
struct W4a4TileFinish {
    GemmArgs a;
    float inv_in;

    static constexpr int kBranches = E == Epilogue::SwiGlu ? 2 : 1;

    template <class S>
    static constexpr int kSharedBytes = S::kBlockTokens * (S::kBlockRows / kBranches + 8) * 2;

    // Runs `each(tile, row, token, count)` on the live outputs, up to eight rows of a token a call.
    template <class S, class Each>
    __device__ __forceinline__ void for_each_eight(__nv_bfloat16* tile, int row_begin,
                                                   int token_begin, int token_end,
                                                   Each each) const {
        constexpr int kEights = S::kBlockRows / kBranches / 8;
        for (int item = static_cast<int>(threadIdx.x) - S::kProducerThreads;
             item < S::kBlockTokens * kEights; item += S::kConsumerThreads) {
            const int t = item / kEights, r = item % kEights * 8;
            const int count = min(8, a.rows - row_begin - r);
            if (token_begin + t < token_end && count > 0)
                each(tile + t * (kEights * 8 + 8) + r, row_begin + r, token_begin + t, count);
        }
    }

    template <class S, class Finish>
    __device__ __forceinline__ void round_tile(__nv_bfloat16* tile,
                                               const float (&acc)[S::kMmaTokens][S::kMmaRows][4],
                                               int row_begin, Finish finish) const {
        constexpr int kFragments = S::kMmaRows / kBranches;
        const int tid            = static_cast<int>(threadIdx.x) - S::kProducerThreads;
        const int warp = tid >> 5, lane = tid & 31;
        const int t0     = warp / S::kWarpsRows * S::kWarpTokens + (lane >> 2);
        const int r0     = warp % S::kWarpsRows * (S::kWarpRows / kBranches) + 2 * (lane & 3);
        const auto scale = [&](int row) {
            return Nvfp4Decoder::row_scale(a, a.row_begin + min(row, a.rows - 1)) * inv_in;
        };
        const auto up_scale = [&](int row) {
            return kBranches == 1 ? 0.0F
                                  : Nvfp4Decoder::row_scale(a, a.row_begin + a.up_offset +
                                                                   min(row, a.rows - 1)) *
                                        inv_in;
        };
#pragma unroll
        for (int mr = 0; mr < kFragments; ++mr) {
            const int r         = r0 + mr * 8;
            const float s[2]    = {scale(row_begin + r), scale(row_begin + r + 1)};
            const float s_up[2] = {up_scale(row_begin + r), up_scale(row_begin + r + 1)};
#pragma unroll
            for (int mt = 0; mt < S::kMmaTokens; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    auto* at = reinterpret_cast<__nv_bfloat162*>(
                        tile + (t0 + mt * 16 + h * 8) * (S::kBlockRows / kBranches + 8) + r);
                    const __nv_bfloat162 held = E == Epilogue::AddResidual ? *at : __nv_bfloat162{};
                    float v[2];
#pragma unroll
                    for (int c = 0; c < 2; ++c)
                        v[c] =
                            finish(acc[mt][mr][h * 2 + c] * s[c],
                                   acc[mt][mr + (kBranches - 1) * kFragments][h * 2 + c] * s_up[c],
                                   c == 0 ? held.x : held.y);
                    *at = __floats2bfloat162_rn(v[0], v[1]);
                }
            }
        }
    }

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(Output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4],
                int row_begin, int token_begin, int, int token_end) const {
        auto* tile       = reinterpret_cast<__nv_bfloat16*>(scratch);
        const auto round = [&](auto finish) { round_tile<S>(tile, acc, row_begin, finish); };
        const auto whole = [](const OutputSlot& slot, int row, int count) {
            return count == 8 && row + 8 <= slot.end &&
                   reinterpret_cast<std::uintptr_t>(slot.at) % 16 == 0;
        };
        if constexpr (E == Epilogue::SwiGlu) {
            if (a.gelu_gate != 0)
                round([](float gate, float up, auto) { return generic_gelu_tanh(gate) * up; });
            else
                round([](float gate, float up, auto) { return generic_silu(gate) * up; });
        } else if constexpr (E == Epilogue::AddResidual) {
            for_each_eight<S>(tile, row_begin, token_begin, token_end,
                              [&](__nv_bfloat16* to, int row, int token, int count) {
                                  const OutputSlot slot = output_slot(a, row, token);
                                  if (whole(slot, row, count))
                                      return store_vec(to, load_vec<uint4>(slot.at));
                                  for (int i = 0; i < count; ++i)
                                      to[i] = *output_slot(a, row + i, token).at;
                              });
            nvfp4_tma_consumer_barrier<S>();
            round([](float value, float, auto held) { return add_residual(value, held); });
        } else if (a.relu2 != 0) {
            round([](float value, float, auto) { return relu2(value); });
        } else {
            round([](float value, float, auto) { return value; });
        }
        nvfp4_tma_consumer_barrier<S>();
        for_each_eight<S>(tile, row_begin, token_begin, token_end,
                          [&](const __nv_bfloat16* from, int row, int token, int count) {
                              const OutputSlot slot = output_slot(a, row, token);
                              if (whole(slot, row, count))
                                  return store_vec(slot.at, load_vec<uint4>(from));
                              for (int i = 0; i < count; ++i)
                                  *output_slot(a, row + i, token).at = from[i];
                          });
    }
};

struct W4a4TileOutput {}; // the epilogue holds the outputs

} // namespace ninferno::ops::detail::generic
