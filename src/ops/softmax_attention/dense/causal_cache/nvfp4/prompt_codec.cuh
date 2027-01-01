#pragma once

// NVFP4 rows in the prompt kernel (prompt/kernel.cuh): the 4-bit codes of a half tile and the
// scales of their groups of 16 come through a thread's registers and land in shared memory as FP16,
// where the BF16 rows' math (bf16/prompt_codec.cuh) reads them. The cache holds keys and values in
// a Hadamard basis: the queries take it here, and the kernel turns a row's output back.

#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/nvfp4_group16_codec.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/prompt_codec.cuh"

namespace ninferno::ops::detail {

// The NVFP4 groups that a thread brings through its registers: `KeyPairs` pairs of groups side by
// side of each of a tile's rows, a pair a load.
template <int KeyPairs, int Threads>
struct Nvfp4PromptHeld {
    static constexpr int kPairs = kCausalPromptTileKeys * KeyPairs / Threads;
    uint4 codes[kPairs];
    std::uint16_t scales[kPairs];

    // From a row's pair `First` on.
    template <class Geometry, int First>
    __device__ __forceinline__ void ask(const std::uint8_t* from, const std::uint8_t* from_scales,
                                        int page, int kv_head, int valid, int tid) {
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            const int task  = tid + i * Threads;
            const int key   = task / KeyPairs;
            const int group = 2 * (First + task % KeyPairs);
            const bool live = key < valid;
            codes[i] =
                live ? load_vec<uint4>(from + kv_cache_nvfp4_code_index<Geometry>(
                                                  page, kv_head, group * kKVCacheNvfp4Group, key))
                     : make_uint4(0U, 0U, 0U, 0U);
            scales[i] = live ? *reinterpret_cast<const std::uint16_t*>(
                                   from_scales +
                                   kv_cache_nvfp4_scale_index<Geometry>(page, kv_head, group, key))
                             : 0;
        }
    }

    // As FP16 in rows of `RowBytes`, from the pair of dimensions `First` of a row on.
    template <int RowBytes, int First>
    __device__ __forceinline__ void land(unsigned char* tile, int tid) const {
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            const int task    = tid + i * Threads;
            const int key     = task / KeyPairs;
            const int chunk   = 4 * (First + task % KeyPairs);
            unsigned char* to = tile + key * RowBytes;
            const auto put    = [&](int at, auto v) {
                store_vec(to + (((chunk + at) ^ (key & 7)) << 4), v);
            };
            const auto low = kv_cache_nvfp4_dequant_f16x16(
                make_int2(static_cast<int>(codes[i].x), static_cast<int>(codes[i].y)),
                static_cast<std::uint8_t>(scales[i] & 0xff));
            const auto high = kv_cache_nvfp4_dequant_f16x16(
                make_int2(static_cast<int>(codes[i].z), static_cast<int>(codes[i].w)),
                static_cast<std::uint8_t>(scales[i] >> 8));
            put(0, low.lo);
            put(1, low.hi);
            put(2, high.lo);
            put(3, high.hi);
        }
    }
};

struct Nvfp4PromptCodec : Bf16PromptCodec {
    static constexpr CausalPromptCtas kCtas = kNvfp4PromptCtas;
    using Few                               = Nvfp4PromptCodec; // the same tile, half the rows
    static constexpr CausalPromptTurn kTurn = CausalPromptTurn::HeldOverKeys;
    static constexpr bool kRotatedValues    = true;

    struct Cache {
        const std::uint8_t* __restrict__ keys;
        const std::uint8_t* __restrict__ values;
        const std::uint8_t* __restrict__ key_scales;
        const std::uint8_t* __restrict__ value_scales;
    };

    template <class Geometry>
    __device__ __forceinline__ static void query(unsigned char* smem, const __nv_bfloat16* q,
                                                 int q_head, int token, bool valid, int row,
                                                 int lane, Queries&) {
        // Eight dimensions side by side a lane: the transform is the same whichever bits of a
        // dimension's number the lanes hold.
        const uint4 v           = valid
                                      ? load_vec<uint4>(q + causal_q_index<Geometry>(q_head, lane * 8, token))
                                      : make_uint4(0U, 0U, 0U, 0U);
        const unsigned pairs[4] = {v.x, v.y, v.z, v.w};
        float values[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[2 * i]     = __uint_as_float(pairs[i] << 16);
            values[2 * i + 1] = __uint_as_float(pairs[i] & 0xffff0000U);
        }
        normalized_hadamard_d256_inplace(values, lane);
        store_vec(smem + row * kRowBytes + ((lane ^ (row & 7)) << 4),
                  make_uint4(pack_f16x2(values[0], values[1]), pack_f16x2(values[2], values[3]),
                             pack_f16x2(values[4], values[5]), pack_f16x2(values[6], values[7])));
    }

    // Half of the groups of a tile's keys or values.
    static constexpr int kKeyPairs = kKVCacheNvfp4Groups / 4;
    template <int Threads>
    using Held = Nvfp4PromptHeld<kKeyPairs, Threads>;

    template <class Geometry, bool Values, int High, int Threads>
    __device__ __forceinline__ static void ask(Held<Threads>& held, const Cache& cache, int page,
                                               int kv_head, int valid, int tid) {
        held.template ask<Geometry, High * kKeyPairs>(
            Values ? cache.values : cache.keys, Values ? cache.value_scales : cache.key_scales,
            page, kv_head, valid, tid);
    }

    template <int High, int Threads>
    __device__ __forceinline__ static void land(unsigned char* stage, const Held<Threads>& held,
                                                int tid) {
        held.template land<kRowBytes, High * kKeyPairs>(stage, tid);
    }
};

} // namespace ninferno::ops::detail
