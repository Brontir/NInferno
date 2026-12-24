#pragma once

// What the prompt kernel of Gemma 4's FP8 rows (prompt.cuh) has around its arithmetic: which rows
// and keys a CTA has, where a key's row lies, the copies of a tile of 32 keys to shared memory, and
// what becomes of the sums over a block of keys (prompt_cut.h).
//
// A CTA owns 64 query rows of a KV head, a warp 16 of them over all of their keys (heads of 256),
// or two warps share them, half of the head dims each (512).

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/math.cuh"
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/prompt_cut.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace ninferno::ops {

// A CTA of `R` rows of a KV head. Of 64 each warp scores and folds 16 (or half of their dims). A
// CTA of 16 has the scores of a tile taken by its first warps while the others fold the tile before
// (Roles): a part of a few tokens' call takes half the time, on more SMs.
template <int D, int R>
struct Gemma4PromptShape {
    static_assert(D == 256 || D == 512);
    static_assert(R == kGemma4PromptItemRows || (R == kGemma4PromptNarrowRows && D == 512));
    static constexpr bool Roles   = R == kGemma4PromptNarrowRows;
    static constexpr int Halves   = D / 256; // warps that share 16 rows
    static constexpr int Folders  = R / 16 * Halves;
    static constexpr int Warps    = Roles ? 2 * Folders : Folders;
    static constexpr int Threads  = Warps * 32;
    static constexpr int SumLanes = Folders * 32;
    static constexpr int Rows     = R;
    static constexpr int Keys     = 32;
    static constexpr int Codes    = Keys * D;
    static constexpr int Chunks   = 16; // of 16 dims, a warp's 256
    // Heads of 512 are a full layer's (gemma4_prompt_takes): a row sees every key before it, cut
    // into blocks. Those of 256 may have a window, a ring of keys and a call's own beside it.
    static constexpr bool Cuts = D == kGemma4PromptCutHeadDim;
    // Two tiles of keys and two of values.
    static constexpr int KeysAt   = 0;
    static constexpr int ValuesAt = 2 * Codes;
    static constexpr int Staged   = 4 * Codes;
    // A thread copies the 16-byte chunks of one key of a tile: `KeyThreads` threads a key.
    static constexpr int KeyThreads = Threads / Keys;
    static constexpr int KeyCopies  = D / 16 / KeyThreads;
    static_assert(KeyThreads * KeyCopies * 16 == D);
};

namespace detail {

// cp.async to a shared address: 16 bytes past the L1, and 4; `bytes` 0 stores zeros and reads
// nothing.
__device__ __forceinline__ void gemma4_copy16(unsigned to, const void* from, int bytes) {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(to), "l"(from), "r"(bytes));
#endif
}

__device__ __forceinline__ void gemma4_copy4(unsigned to, const void* from, int bytes) {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :
                 : "r"(to), "l"(from), "r"(bytes));
#endif
}

// A barrier that warps may reach from different places of the code.
__device__ __forceinline__ void gemma4_meet() {
    asm volatile("barrier.cta.sync 0;\n" ::: "memory");
}

__device__ __forceinline__ float gemma4_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gemma4_log2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Where the row of a tile's key that a thread copies lies: in the cache's ring, its page pool or
// among the call's own rows; rows nobody in the CTA sees are copied as zeros.
struct Gemma4PromptRow {
    unsigned at; // in rows, from the start of its plane
    bool own;
    bool seen;
};

template <int D, int R>
struct Gemma4PromptWalk {
    using Shape = Gemma4PromptShape<D, R>;

    const Gemma4AttentionArgs& args;
    int warp, lane, gid, tig, half;
    int tokens, group_log2, kv_head, window, p0, p_last;
    bool block;
    int block_row, warp_row;
    int seen_lo, seen_hi, tile0, tiles; // the keys some row of the CTA sees, in tiles
    int clear_lo, clear_hi;             // and those every row of the warp sees
    const std::int32_t* table;
    unsigned plane, own_plane;
    int own_from, lap, own_lap;
    int my_key, my_chunk;
    unsigned my_place;

    // Item `item` of the call, KV head by KV head, each from its last rows, which see the most
    // keys; `row_blocks` a KV head. Its keys, or those of block `key_block` alone (-1: all).
    __device__ __forceinline__ Gemma4PromptWalk(const Gemma4AttentionArgs& a, unsigned base,
                                                int item, int row_blocks, int key_block = -1,
                                                int of = static_cast<int>(threadIdx.x) >> 5)
        : args(a) {
        const int tid = static_cast<int>(threadIdx.x);
        warp          = of;
        lane          = tid & 31;
        gid           = lane >> 2;
        tig           = lane & 3;
        half          = Shape::Halves > 1 ? warp & 1 : 0;

        tokens     = args.tokens;
        group_log2 = 31 - __clz(args.q_heads / args.kv_heads);
        window     = Shape::Cuts ? 0 : args.window;
        block      = args.block != 0;
        p0         = args.positions[0];
        // A padding column (positions repeating the last real one) is the last real column again.
        p_last    = gemma4_call_end(args.positions, tokens) - 1;
        kv_head   = item / row_blocks;
        block_row = (row_blocks - 1 - (item - kv_head * row_blocks)) * Shape::Rows;
        warp_row  = block_row + warp % Shape::Folders / Shape::Halves * 16;

        const int end_row = min(block_row + Shape::Rows, tokens << group_log2) - 1;
        seen_lo           = oldest(position(block_row));
        seen_hi           = block ? p_last : position(end_row);
        if (key_block >= 0) {
            seen_lo = key_block * kGemma4PromptBlockKeys;
            seen_hi = min(seen_hi, seen_lo + kGemma4PromptBlockKeys - 1);
        }
        tile0            = seen_lo / Shape::Keys;
        tiles            = seen_hi / Shape::Keys + 1;
        const bool whole = warp_row + 15 <= end_row;
        clear_lo         = whole ? oldest(position(warp_row + 15)) : 0x7fffffff;
        clear_hi         = !whole ? -1 : block ? p_last : position(warp_row);

        const int binding = gemma4_kv_binding(args.kv, args.batch_row);
        table             = gemma4_kv_table(args.kv, binding);
        plane             = static_cast<unsigned>(gemma4_kv_plane_offset(args.kv, binding) / D +
                                                  static_cast<std::int64_t>(kv_head) * args.capacity);
        own_plane         = static_cast<unsigned>(kv_head * args.call_capacity);
        own_from          = !Shape::Cuts && args.call_k != nullptr ? p0 : 0x7fffffff;
        // The laps a ring has behind it: the keys of a CTA take in one end of its storage at most.
        lap      = Shape::Cuts ? 0 : seen_lo / args.capacity * args.capacity;
        own_lap  = args.call_k != nullptr ? p0 / args.call_capacity * args.call_capacity : 0;
        my_key   = tid / Shape::KeyThreads;
        my_chunk = tid % Shape::KeyThreads;
        my_place = base + my_key * D;
    }

    __device__ __forceinline__ int position(int row) const {
        return min(p0 + (row >> group_log2), p_last);
    }

    __device__ __forceinline__ int oldest(int p) const {
        return !Shape::Cuts && window > 0 ? max(0, p - window + 1) : 0;
    }

    __device__ __forceinline__ bool live(int row) const { return (row >> group_log2) < tokens; }

    // The keys a row sees; of a row past the call none.
    __device__ __forceinline__ int first_key(int row) const {
        return live(row) ? oldest(position(row)) : 0x7fffffff;
    }

    __device__ __forceinline__ int last_key(int row) const {
        return !live(row) ? -1 : block ? p_last : position(row);
    }

    // Whether every row of the warp sees all of a tile's keys.
    __device__ __forceinline__ bool clear(int tile) const {
        const int key = tile * Shape::Keys;
        return key >= clear_lo && key + Shape::Keys - 1 <= clear_hi;
    }

    // A row's head in Q and in the output, in values.
    __device__ __forceinline__ std::int64_t head_of(int row) const {
        return (static_cast<std::int64_t>(row >> group_log2) * args.q_heads +
                (kv_head << group_log2) + (row & ((1 << group_log2) - 1))) *
               D;
    }

    // The lane's values of a row of Q: dims 16c + 4 tig and the three after it of the warp's.
    __device__ __forceinline__ void query(int row, float (&q)[Shape::Chunks][4]) const {
        const bool some          = live(row);
        const __nv_bfloat16* src = args.q + head_of(row) + half * 256 + 4 * tig;
#pragma unroll
        for (int c = 0; c < Shape::Chunks; ++c) {
            const uint2 v =
                some ? __ldg(reinterpret_cast<const uint2*>(src + 16 * c)) : make_uint2(0u, 0u);
            unsigned bits[4];
            unpack_bf16x2_to_fp32_bits(v.x, bits[0], bits[1]);
            unpack_bf16x2_to_fp32_bits(v.y, bits[2], bits[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) { q[c][i] = __uint_as_float(bits[i]); }
        }
    }

    // The row of the key of `tile` whose chunks the thread copies.
    __device__ __forceinline__ Gemma4PromptRow find(int tile) const {
        const int key = tile * Shape::Keys + my_key;
        Gemma4PromptRow row;
        row.own  = !Shape::Cuts && key >= own_from;
        row.seen = key >= seen_lo && key <= seen_hi;
        if (table != nullptr) {
            row.at = plane + static_cast<unsigned>(gemma4_kv_page_slot(table, key));
        } else if constexpr (Shape::Cuts) {
            row.at = plane + static_cast<unsigned>(key);
        } else {
            const int turn = row.own ? args.call_capacity : args.capacity;
            const int slot = key - (row.own ? own_lap : lap);
            row.at         = (row.own ? own_plane : plane) +
                     static_cast<unsigned>(slot >= turn ? slot - turn : slot);
        }
        return row;
    }

    __device__ __forceinline__ const std::uint8_t*
    codes_of(const Gemma4PromptRow& row, const void* cache, const void* own) const {
        return static_cast<const std::uint8_t*>(row.own ? own : cache) +
               static_cast<std::size_t>(row.at) * D + my_chunk * 16;
    }

    // The chunks of a key lie XORed with its number: an ldmatrix reads one chunk of eight keys. A
    // copy holds its registers until it leaves the queue: compute the addresses of all first.
    __device__ __forceinline__ void copy_codes(unsigned to, const std::uint8_t* from,
                                               int bytes) const {
#pragma unroll
        for (int i = 0; i < Shape::KeyCopies; ++i) {
            const int chunk = my_chunk + i * Shape::KeyThreads;
            const int place = Shape::KeyThreads == 8 ? (((my_chunk ^ my_key) & 7) << 4) + i * 128
                                                     : (chunk ^ (my_key & 7)) << 4;
            gemma4_copy16(to + place, from + i * Shape::KeyThreads * 16, bytes);
        }
    }

    __device__ __forceinline__ void stage_keys(const Gemma4PromptRow& row, int tile) const {
        copy_codes(my_place + Shape::KeysAt + (tile & 1) * Shape::Codes,
                   codes_of(row, args.cache_k, args.call_k), row.seen ? 16 : 0);
    }

    __device__ __forceinline__ void stage_values(const std::uint8_t* from, bool seen,
                                                 int tile) const {
        copy_codes(my_place + Shape::ValuesAt + (tile & 1) * Shape::Codes, from, seen ? 16 : 0);
    }

    __device__ __forceinline__ const float* key_scale(const Gemma4PromptRow& row) const {
        return (row.own ? args.call_k_scale : args.k_scale) + row.at;
    }

    __device__ __forceinline__ const float* value_scale(const Gemma4PromptRow& row) const {
        return (row.own ? args.call_v_scale : args.v_scale) + row.at;
    }

    // What an ldmatrix of a lane reads, past the start of a tile's codes: four 8 x 16-byte
    // matrices, chunks c and c + 1 of two times eight keys; and the same chunk of all 32 keys of V.
    // The place of the k-th of eight pairs of chunks, by the chunk pair_of(k), and of the i-th of
    // sixteen chunks: a register's address serves two loads.
    __device__ __forceinline__ unsigned keys_at() const {
        return ((lane >> 4) * 8 + (lane & 7)) * D + half * 256 +
               ((((lane >> 3) & 1) ^ (lane & 7)) << 4);
    }

    __device__ __forceinline__ unsigned values_at() const {
        return ((lane >> 3) * 8 + (lane & 7)) * D + half * 256 + ((lane & 7) << 4);
    }

    static __device__ __forceinline__ unsigned pair_place(unsigned at, int k) {
        return (at ^ ((k >> 1) << 5)) + (k & 1) * 128;
    }

    static __device__ __forceinline__ constexpr int pair_of(int k) {
        return (k >> 1) + (k & 1) * 4;
    }

    static __device__ __forceinline__ unsigned chunk_place(unsigned at, int i) {
        return (at ^ ((i >> 1) << 4)) + (i & 1) * 128;
    }

    static __device__ __forceinline__ constexpr int chunk_of(int i) {
        return (i >> 1) + (i & 1) * 8;
    }

    // Writes the lane's part of an output row: `value(c, i)` is dim 16c + i of the warp's for the
    // lane's column, 4 tig + i.
    template <typename Value>
    __device__ __forceinline__ void write(int row, const Value& value) const {
        __nv_bfloat16* const to = args.out + head_of(row) + half * 256 + 4 * tig;
#pragma unroll
        for (int c = 0; c < Shape::Chunks; ++c) {
            store_vec(to + 16 * c, make_uint2(pack_bf16x2(value(c, 0), value(c, 1)),
                                              pack_bf16x2(value(c, 2), value(c, 3))));
        }
    }
};

// The sums so far of the lane's rows, gid and gid + 8 of the warp's: of V by P (acc[2c + i]: dim
// 16c + 2 gid + i of the warp's, two rows by two columns) and of P. They are in units of
// 2^unit(exponent) of the weights. A new unit multiplies all of them, for every row of the warp
// that needs one, so it changes seldom.
struct Gemma4PromptSums {
    static constexpr int Quads = 32;
    // From sm_120 on the MMA adds codes of the weights in the sums' unit. The unit leaves a factor
    // of four above the largest weight so far for one to come: 2 of the 18 bits between the
    // largest code and the least.
    static constexpr bool Coded = kGemma4BuildArch >= 120;
    static constexpr float Room = 2.0f;
    // Before, the codes are in a unit of their tile's, and the sums' only keeps them in FP32's
    // range: a power of 2^32.
    static constexpr float Step = 32.0f;

    float acc[Quads][4];
    float sum[2];
    float exponent[2]; // of the unit; before sm_120 of the largest weight, rounded up

    // The exponent with a tile whose largest weight is 2^most.
    static __device__ __forceinline__ float grown(float exponent, float most) {
        if constexpr (Coded) {
            return most > exponent ? most + Room : exponent;
        } else {
            return fmaxf(exponent, ceilf(most));
        }
    }

    static __device__ __forceinline__ float unit(float exponent) {
        if constexpr (Coded) {
            return exponent;
        } else {
            return Step * ceilf(exponent * (1.0f / Step));
        }
    }

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int n = 0; n < Quads; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }
        sum[0] = sum[1] = 0.0f;
        exponent[0] = exponent[1] = -1e30f;
    }
};

// Writes the outputs of the lane's rows: `sum(n, i)` of V as in Gemma4PromptSums::acc over
// `weights`.
template <typename Walk, typename Sum>
__device__ __forceinline__ void gemma4_prompt_write(const Walk& walk, const float (&weights)[2],
                                                    const Sum& sum) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row      = walk.warp_row + walk.gid + 8 * r;
        const float weight = 1.0f / warp_sum<4>(weights[r]);
        if (!walk.live(row)) { continue; }
        walk.write(row, [&](int c, int i) { // + 0: a sum of -0 is the same as one of 0
            return __fmaf_rn(sum(2 * c + (i & 1), 2 * r + (i >> 1)), weight, 0.0f);
        });
    }
}

// The sums of a key block, those of V rounded to FP16, two to a register. Blocks are joined in this
// form alone, in the order of the text, and the joined sums are rounded to it again: what a row
// gets depends neither on who summed which block nor on where the sums waited.
struct Gemma4PromptBlockSums {
    static constexpr int Quads   = Gemma4PromptSums::Quads;
    static constexpr int Vectors = Quads / 2;
    static_assert(Vectors + 1 == kGemma4PromptSumVectors);
    unsigned v[Quads][2];
    float sum[2];
    float exponent[2];

    static __device__ __forceinline__ __half2 pair(unsigned bits) {
        return *reinterpret_cast<const __half2*>(&bits);
    }

    static __device__ __forceinline__ unsigned bits(const __half2& pair) {
        return *reinterpret_cast<const unsigned*>(&pair);
    }

    // What takes the sums of half a million keys into FP16's range: a key adds a code of V, 448 at
    // most, by a weight of one of 448. Before sm_120 the sums have that factor (prompt.cuh), but in
    // a unit of their own.
    static __device__ __forceinline__ float down(float exponent) {
        if constexpr (Gemma4PromptSums::Coded) {
            return 0x1p-21f;
        } else {
            return exp2_approx_ftz(__fsub_rn(Gemma4PromptSums::unit(exponent), exponent));
        }
    }

    // Rounds the sums. A kernel has no registers beside its 128 in FP32: clear those before others
    // come in.
    __device__ __forceinline__ void round(const Gemma4PromptSums& of) {
        const float by[2] = {down(of.exponent[0]), down(of.exponent[1])};
#pragma unroll
        for (int n = 0; n < Quads; ++n) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                v[n][r] = bits(__floats2half2_rn(__fmul_rn(of.acc[n][2 * r], by[r]),
                                                 __fmul_rn(of.acc[n][2 * r + 1], by[r])));
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            sum[r]      = __fmul_rn(of.sum[r], by[r]);
            exponent[r] = of.exponent[r];
        }
    }

    // Vector n of the lane lies at at[n * step].
    __device__ __forceinline__ void store(float4* at, int step) const {
#pragma unroll
        for (int n = 0; n < Vectors; ++n) {
            store_vec(at + n * step,
                      make_uint4(v[2 * n][0], v[2 * n][1], v[2 * n + 1][0], v[2 * n + 1][1]));
        }
        store_vec(at + Vectors * step, make_float4(sum[0], sum[1], exponent[0], exponent[1]));
    }

    __device__ __forceinline__ void load(const float4* at, int step) {
        uint4 x[Vectors];
#pragma unroll
        for (int n = 0; n < Vectors; ++n) {
            x[n] = load_vec<uint4>(reinterpret_cast<const uint4*>(at) + n * step);
        }
        const float4 of = load_vec<float4>(at + Vectors * step);
#pragma unroll
        for (int n = 0; n < Vectors; ++n) {
            v[2 * n][0]     = x[n].x;
            v[2 * n][1]     = x[n].y;
            v[2 * n + 1][0] = x[n].z;
            v[2 * n + 1][1] = x[n].w;
        }
        sum[0]      = of.x;
        sum[1]      = of.y;
        exponent[0] = of.z;
        exponent[1] = of.w;
    }

    // Joins the blocks `before` these, in FP16. The order of the operands is in the bytes: every
    // joining is this one.
    __device__ __forceinline__ void follow(const Gemma4PromptBlockSums& before) {
        __half2 its[2], own[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float top = fmaxf(before.exponent[r], exponent[r]);
            const __half a  = __float2half_rn(exp2_approx_ftz(__fsub_rn(before.exponent[r], top)));
            const __half b  = __float2half_rn(exp2_approx_ftz(__fsub_rn(exponent[r], top)));
            its[r]          = __halves2half2(a, a);
            own[r]          = __halves2half2(b, b);
            sum[r] = __fmaf_rn(before.sum[r], __half2float(a), __fmul_rn(sum[r], __half2float(b)));
            exponent[r] = top;
        }
#pragma unroll
        for (int n = 0; n < Quads; ++n) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                v[n][r] =
                    bits(__hfma2(pair(before.v[n][r]), its[r], __hmul2(pair(v[n][r]), own[r])));
            }
        }
    }

    template <typename Walk>
    __device__ __forceinline__ void write(const Walk& walk) const {
        gemma4_prompt_write(walk, sum, [&](int n, int i) {
            const float2 two = __half22float2(pair(v[n][i >> 1]));
            return (i & 1) ? two.y : two.x;
        });
    }
};

// One launch of a call (prompt_cut.h): first a CTA for each sweep, over all the keys of an item, or
// for each item of an uncut call; then one for each part of the tail, over a key block: part n is
// block n / tail of its item n % tail, so CTAs on the same keys run at a time. The sweeps come with
// the first parts: an SM takes the next CTA when it is free, and no wave waits for the slowest.
struct Gemma4PromptWork {
    std::int32_t row_blocks; // items a KV head
    std::int32_t swept;      // items before the tail
    std::int32_t sweeps;     // those that this launch sweeps, all of them or none
    std::int32_t tail;       // items after them; 0: the call is uncut or all swept
    std::int32_t part;       // the first part of this launch,
    std::int32_t parts;      // how many it has
    std::int32_t last;       // nonzero: the call's last, whose merge writes the output
    float4* states;          // by item, the sums of its blocks before
    float4* sums;            // of each part of this launch
};

// What a CTA has in hand.
struct Gemma4PromptPart {
    int item;
    int block = -1; // of its keys; -1: all of them
    int slot  = -1; // where its sums go; -1: into the output

    __device__ __forceinline__ explicit Gemma4PromptPart(const Gemma4PromptWork& work)
        : item(static_cast<int>(blockIdx.x)) {
        const int n = item - work.sweeps;
        if (work.tail > 0 && n >= 0) {
            item  = work.swept + (work.part + n) % work.tail;
            block = (work.part + n) / work.tail;
            slot  = n;
        }
    }
};

// Where the sums of a part's key blocks go. A kernel that walks over more than one (Sweep) is
// another than one that has a single block.
template <int D, int R, bool Sweep>
struct Gemma4PromptBlocks {
    using Shape                = Gemma4PromptShape<D, R>;
    static constexpr int Lanes = Shape::SumLanes;
    static constexpr int Slot  = kGemma4PromptSumVectors * Lanes; // vectors of an item's sums
    static_assert(!Sweep || Shape::Cuts);

    const Gemma4PromptWork& work;
    const Gemma4PromptPart& part;
    const Gemma4PromptWalk<D, R>& walk;

    // Whether a block of a sweep ends before `tile`, which is not past its last.
    __device__ __forceinline__ bool turns(int tile) const {
        return Sweep && tile > walk.tile0 && tile % kGemma4PromptBlockTiles == 0;
    }

    // Leaves the sums of the block that ends before `tile`, those of the blocks before it joined.
    __device__ __forceinline__ void leave(const Gemma4PromptSums& sums, int tile) const {
        Gemma4PromptBlockSums block;
        block.round(sums);
        if (tile > walk.tile0 + kGemma4PromptBlockTiles) { block.follow(waiting()); }
        block.store(state(), Lanes);
    }

    // After the last tile: a part of the tail leaves its sums to the merge, a sweep writes its
    // rows.
    __device__ __forceinline__ void end(const Gemma4PromptSums& sums) const {
        if constexpr (Shape::Cuts) {
            Gemma4PromptBlockSums block;
            block.round(sums);
            if (Sweep && walk.tiles > walk.tile0 + kGemma4PromptBlockTiles) {
                block.follow(waiting());
            }
            if (part.slot >= 0) {
                block.store(work.sums + part.slot * Slot + threadIdx.x % Lanes, Lanes);
            } else {
                block.write(walk);
            }
        } else {
            gemma4_prompt_write(walk, sums.sum, [&](int n, int i) { return sums.acc[n][i]; });
        }
    }

private:
    // The sums of a sweep's blocks before the one in hand.
    __device__ __forceinline__ float4* state() const {
        return work.states + part.item * Slot + threadIdx.x % Lanes;
    }

    __device__ __forceinline__ Gemma4PromptBlockSums waiting() const {
        Gemma4PromptBlockSums before;
        before.load(state(), Lanes);
        return before;
    }
};

} // namespace detail

// Joins the parts of a launch to the sums of the blocks before them, a warp of an item a CTA.
template <int D, int R>
__launch_bounds__(32) __global__
    void gemma4_prompt_merge_kernel(const Gemma4AttentionArgs args,
                                    const detail::Gemma4PromptWork work) {
    using Shape        = Gemma4PromptShape<D, R>;
    constexpr int Slot = detail::Gemma4PromptBlocks<D, R, false>::Slot;
    const int of       = static_cast<int>(blockIdx.x) / Shape::Folders;
    const int warp     = static_cast<int>(blockIdx.x) % Shape::Folders;
    const int at       = warp * 32 + static_cast<int>(threadIdx.x);
    const detail::Gemma4PromptWalk<D, R> walk(args, 0, work.swept + of, work.row_blocks, -1, warp);
    float4* const state = work.states + (work.swept + of) * Slot + at;
    // The item's blocks in this launch, up to the end of its keys.
    const int first = div_up(max(work.part - of, 0), work.tail);
    const int end   = min(div_up(max(work.part + work.parts - of, 0), work.tail),
                          div_up(walk.tiles, kGemma4PromptBlockTiles));
    detail::Gemma4PromptBlockSums sums;
    if (first > 0) { sums.load(state, Shape::SumLanes); }
#pragma unroll 1
    for (int b = first; b < end; ++b) {
        detail::Gemma4PromptBlockSums next;
        next.load(work.sums + (b * work.tail + of - work.part) * Slot + at, Shape::SumLanes);
        if (b > 0) { next.follow(sums); }
        sums = next;
    }
    if (work.last) {
        sums.write(walk);
    } else if (first < end) {
        sums.store(state, Shape::SumLanes);
    }
}

} // namespace ninferno::ops
