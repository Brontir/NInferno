#pragma once

// K8V4 rows in the prompt kernel (prompt/kernel.cuh): FP8's keys and queries
// (fp8/prompt_codec.cuh), and NVFP4's values (nvfp4/prompt_codec.cuh) in FP16, half the dimensions
// at a time. A tile's keys and each half of its values are 16 KB: they take two places of shared
// memory in turn, each part coming in while the one before is used. Both are in the cache's
// Hadamard basis, and the kernel turns a row's output back.

#include "ops/softmax_attention/dense/causal_cache/fp8/prompt_codec.cuh"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/prompt_codec.cuh"

namespace ninferno::ops::detail {

struct K8v4PromptCodec : Fp8PromptCodec {
    using Few                               = K8v4PromptCodec;
    static constexpr int kPlaceBytes        = kTileBytes + kScaleBytes; // the scales: the keys'
    static constexpr int kStageBytes        = 2 * kPlaceBytes;
    static constexpr int kSweepStages       = 1;
    static constexpr CausalPromptCtas kCtas = kK8v4PromptCtas;
    static constexpr CausalPromptTurn kTurn = CausalPromptTurn::HeldValues;
    static constexpr bool kRotatedValues    = true;
    static constexpr int kStateParts        = 2;
    static constexpr bool kInterleaved      = false; // as BF16's values
    static constexpr int kValuesAt          = 0;

    struct Cache {
        const std::uint8_t* __restrict__ keys;
        const std::uint8_t* __restrict__ values;
        const __half* __restrict__ key_scales;
        const std::uint8_t* __restrict__ value_scales;
    };

    struct ValueScales {};

    template <class Geometry, unsigned Parts, int Threads>
    __device__ __forceinline__ static void issue(unsigned char* place, const Cache& cache, int page,
                                                 int kv_head, int valid, int tid) {
        static_assert(Parts == kPromptKeys);
        Fp8PromptCodec::issue<Geometry, Parts, Threads, kTileBytes>(
            place, {cache.keys, nullptr, cache.key_scales, nullptr}, page, kv_head, valid, tid);
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    scores(CausalPromptScores& score, const unsigned char* smem, const unsigned char* place,
           const Queries& queries, int row_base, int lane) {
        scores_over<From, To>(score, smem, place, place + kTileBytes, queries, row_base, lane);
    }

    // Half of the groups of a tile's values.
    static constexpr int kKeyPairs = kKVCacheNvfp4Groups / 4;
    template <int Threads>
    using Held = Nvfp4PromptHeld<kKeyPairs, Threads>;

    template <class Geometry, bool Values, int High, int Threads>
    __device__ __forceinline__ static void ask(Held<Threads>& held, const Cache& cache, int page,
                                               int kv_head, int valid, int tid) {
        static_assert(Values);
        held.template ask<Geometry, High * kKeyPairs>(cache.values, cache.value_scales, page,
                                                      kv_head, valid, tid);
    }

    static constexpr int kValueRowBytes = kCausalHeadDim; // half of its dimensions in FP16

    template <int High, int Threads>
    __device__ __forceinline__ static void land(unsigned char* place, const Held<Threads>& held,
                                                int tid) {
        held.template land<kValueRowBytes, 0>(place, tid);
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    values(CausalPromptSums& acc, const CausalPromptWeights& pa, const unsigned char* place,
           ValueScales&, float alpha0, float alpha1, int lane) {
        static_assert(To - From == 1);
        causal_prompt_f16_values<From, To, kValueRowBytes, From * kCausalPromptDimBlocks / 2>(
            acc, pa, place, alpha0, alpha1, lane);
    }
};

} // namespace ninferno::ops::detail
