#pragma once

// What the prompt kernel of Gemma 4's FP8 rows (prompt.cuh) has around its arithmetic: which rows
// and keys a CTA has, where a key's row lies, the copies of a tile of 32 keys to shared memory, and
// what becomes of the sums over a block of keys (prompt_cut.h).
//
// A CTA owns 64 query rows of a KV head, a warp 16 of them over all of their keys (heads of 256),
// or two warps share them, half of the head dims each (512). Or it owns 16 of a call that has few,
// and its warps share a tile's work (Gemma4PromptStage).

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/math.cuh"
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/prompt_cut.h"

#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace ninferno::ops {

// A CTA of `R` rows of a KV head. Of 64 each warp scores and folds 16 (or half of their dims). One
// of 16 is a part of a few tokens' call, which leaves most of the board idle: its warps are the
// stages of a line (Line), and a tile takes as long as the slowest of them.
template <int D, int R>
struct Gemma4PromptShape {
    static_assert(D == 256 || D == 512);
    static_assert(R == kGemma4PromptItemRows || R == kGemma4PromptNarrowRows);
    static constexpr bool Line    = R == kGemma4PromptNarrowRows;
    static constexpr int Halves   = D / 256;         // of 256 dims
    static constexpr int Folders  = R / 16 * Halves; // sixteens of rows, by halves of the dims
    static constexpr int Warps    = Line ? 4 * Halves + 2 : Folders;
    static constexpr int Threads  = Warps * 32;
    static constexpr int SumLanes = Folders * 32;
    static constexpr int Rows     = R;
    static constexpr int Dims     = D;
    static constexpr int Keys     = 32;
    static constexpr int Codes    = Keys * D;
    static constexpr int Chunks   = 16;                         // of 16 dims, a half's 256
    static constexpr int Slice    = Line ? Chunks / 2 : Chunks; // those a warp has sums of
    // Heads of 512 are a full layer's (gemma4_prompt_takes): a row sees every key before it, cut
    // into blocks. Those of 256 may have a window, a ring of keys and a call's own beside it.
    static constexpr bool Cuts = D == kGemma4PromptCutHeadDim;
    // NINFERNO-SPECIAL(arch:sm75): Turing copies nothing to shared memory by itself, and an SM has
    // 64 KiB of it. A CTA has one tile of each there. Its threads load the next one between two
    // barriers, from the L2, which they asked for it a step before.
    static constexpr bool Held = kGemma4BuildArch < 80;
    // Tiles in shared memory: the one in hand and the one on its way. The steps of a line are
    // shorter than a read of memory: it sends for its keys two of them ahead, and for its values
    // where there is room for a third tile of those, too.
    static constexpr int KeyTiles   = Held ? 1 : Line ? 3 : 2;
    static constexpr int ValueTiles = Held ? 1 : Line && D == 256 ? 3 : 2;
    static constexpr int KeysAt     = 0;
    static constexpr int ValuesAt   = KeyTiles * Codes;
    static constexpr int Staged     = ValuesAt + ValueTiles * Codes;
    // The threads of the first `Copiers` warps copy the 16-byte chunks of one key of a tile each,
    // `KeyThreads` threads a key.
    static constexpr int Copiers    = Line ? 4 * Halves : Warps;
    static constexpr int KeyThreads = Copiers * 32 / Keys;
    static constexpr int KeyCopies  = D / 16 / KeyThreads;
    static_assert(KeyThreads * KeyCopies * 16 == D);
};

namespace detail {

// cp.async to a shared address: 16 bytes past the L1, and 4; `bytes` 0 stores zeros and reads
// nothing.
__device__ __forceinline__ void gemma4_copy16(unsigned to, const void* from, int bytes) {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :
                 : "r"(to), "l"(from), "r"(bytes));
#else
    const uint4 x = bytes != 0 ? __ldg(static_cast<const uint4*>(from)) : make_uint4(0, 0, 0, 0);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "r"(to), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w)
                 : "memory");
#endif
}

// Asks the L2 for the 32 bytes at an address.
__device__ __forceinline__ void gemma4_ask(const void* from) {
    asm volatile("prefetch.global.L2 [%0];\n" : : "l"(from));
}

__device__ __forceinline__ void gemma4_copy4(unsigned to, const void* from, int bytes) {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :
                 : "r"(to), "l"(from), "r"(bytes));
#else
    const unsigned x = bytes != 0 ? __ldg(static_cast<const unsigned*>(from)) : 0u;
    asm volatile("st.shared.b32 [%0], %1;\n" : : "r"(to), "r"(x) : "memory");
#endif
}

// What a warp of a line does with a tile: it scores half of the keys with half of the dims, or sums
// up 128 dims of the values, or turns the scores of eight rows into weights. The four parts of an
// SM take a CTA's warps in turn, so each has the same matrix products to run.
struct Gemma4PromptStage {
    enum Kind { Score, Fold, Weigh } kind;

    int half; // of the dims
    int part; // the first or the second of the keys, the half's dims or the rows

    __device__ __forceinline__ Gemma4PromptStage(int warp, int halves) {
        kind = warp < 2 * halves ? Score : warp < 4 * halves ? Fold : Weigh;
        half = kind == Weigh ? 0 : (warp >> 1) & (halves - 1);
        part = warp & 1;
    }
};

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

// What a CTA of a decode call (Gemma4PromptWalk<D, R, true>) has of its own: the call's slice of
// its batch row, and the keys of its split, counted from the first of them.
struct Gemma4StepPart {
    Gemma4BatchRow row;
    int kv_head;
    int split;
    int origin = 0;

    __device__ __forceinline__ Gemma4StepPart(const Gemma4AttentionArgs& args, int head_dim)
        : row(gemma4_batch_row(args, static_cast<int>(blockIdx.z) / args.kv_heads, head_dim)),
          kv_head(static_cast<int>(blockIdx.z) % args.kv_heads),
          split(static_cast<int>(blockIdx.y)) {}
};

struct Gemma4NoStep {};

// `Step`: of a decode call, whose CTAs are split as gemma4_attention_kernel's (kernel.cuh).
template <int D, int R, bool Step = false>
struct Gemma4PromptWalk {
    using Shape = Gemma4PromptShape<D, R>;
    // Columns may stand beside the chain (gemma4_attention's places).
    static constexpr bool Beside = Step;

    const Gemma4AttentionArgs& args;
    std::conditional_t<Step, Gemma4StepPart, Gemma4NoStep> step;
    int warp, lane, gid, tig, half;
    int tokens, group_log2, kv_head, window, p0, p_last;
    bool block;
    int block_row, warp_row;
    int seen_lo, seen_hi, tile0, tiles; // the keys some row of the CTA sees, in tiles
    int clear_lo, clear_hi;             // and those every row of the warp sees
    const std::int32_t* table;
    unsigned plane, own_plane;
    int own_from, lap, own_lap;
    bool copies;
    int my_key, my_chunk;
    unsigned my_place;

    // Item `item` of the call, KV head by KV head, each from its last rows, which see the most
    // keys; `row_blocks` a KV head. Its keys, or those of block `key_block` alone (-1: all). `of`:
    // which of the item's Folders, the thread's warp but in a line.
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
        warp_row  = block_row + warp / Shape::Halves * 16;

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
        copies   = Shape::Copiers == Shape::Warps || tid < Shape::Copiers * 32;
        my_key   = copies ? tid / Shape::KeyThreads : 0;
        my_chunk = copies ? tid % Shape::KeyThreads : 0;
        my_place = base + my_key * D;
    }

    // Rows 16 x and up of a KV head's in a decode call, over the keys of one of its splits.
    __device__ __forceinline__ Gemma4PromptWalk(const Gemma4AttentionArgs& a, unsigned base,
                                                const Gemma4StepPart& part, int of)
        : args(a), step(part) {
        static_assert(Step && Shape::Line);
        const int tid = static_cast<int>(threadIdx.x);
        warp          = of;
        lane          = tid & 31;
        gid           = lane >> 2;
        tig           = lane & 3;
        half          = Shape::Halves > 1 ? warp & 1 : 0;
        tokens        = args.tokens;
        group_log2    = 31 - __clz(args.q_heads / args.kv_heads);
        window        = Shape::Cuts ? 0 : args.window;
        block         = args.block != 0;
        p0            = step.row.positions[0];
        p_last        = gemma4_call_end(step.row.positions, tokens) - 1;
        kv_head       = step.kv_head;
        block_row     = static_cast<int>(blockIdx.x) * Shape::Rows;
        warp_row      = block_row;

        int lo = 0, hi = 0, begin = 0, end = 0, active = 0;
        gemma4_union_range(step.row.positions, tokens, window, lo, hi);
        gemma4_split_range(lo, hi, args.splits, Shape::Keys, step.split, begin, end, active);
        const bool beside = step.row.places != nullptr;
        const int first   = position(block_row);
        const int last    = position(min(block_row + Shape::Rows, tokens << group_log2) - 1);
        seen_lo           = max(begin, oldest(beside ? p0 : first));
        seen_hi           = min(end - 1, block ? p_last : last);
        step.origin       = seen_lo;
        tile0             = 0;
        // Past the call's keys: none. A split may have none that these rows see: a tile of zeros.
        tiles    = step.split < active ? max(1, div_up(seen_hi + 1 - seen_lo, Shape::Keys)) : 0;
        clear_lo = oldest(beside ? p_last : last);
        clear_hi = beside ? p0 - 1 : block ? p_last : first;

        const int binding = gemma4_kv_binding(args.kv, step.row.batch_row);
        table             = gemma4_kv_table(args.kv, binding);
        plane             = static_cast<unsigned>(gemma4_kv_plane_offset(args.kv, binding) / D +
                                                  static_cast<std::int64_t>(kv_head) * args.capacity);
        own_plane         = 0;
        own_from          = 0x7fffffff;
        lap               = Shape::Cuts ? 0 : seen_lo / args.capacity * args.capacity;
        own_lap           = 0;
        copies            = tid < Shape::Copiers * 32;
        my_key            = copies ? tid / Shape::KeyThreads : 0;
        my_chunk          = copies ? tid % Shape::KeyThreads : 0;
        my_place          = base + my_key * D;
    }

    // The first key of a tile. A prompt's tiles lie by their place in the text, a step's from the
    // first key of its split.
    __device__ __forceinline__ int key_of(int tile) const {
        if constexpr (Step) {
            return step.origin + tile * Shape::Keys;
        } else {
            return tile * Shape::Keys;
        }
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

    // The keys a row of a decode call sees. One past the call leaves nothing behind.
    __device__ __forceinline__ Gemma4VisibleKeys<true> visible(int row) const {
        static_assert(Step);
        return gemma4_visible_keys(step.row, min(row >> group_log2, tokens - 1), p0, p_last, window,
                                   block);
    }

    // Whether every row of the warp sees all of a tile's keys.
    __device__ __forceinline__ bool clear(int tile) const {
        int key = 0; // (as in find)
        if constexpr (kGemma4RowInt8) {
            key = key_of(tile);
        } else {
            key = tile * Shape::Keys;
        }
        return key >= clear_lo && key + Shape::Keys - 1 <= clear_hi;
    }

    // A row's head in Q and in the output, in values.
    __device__ __forceinline__ std::int64_t head_of(int row) const {
        return (static_cast<std::int64_t>(row >> group_log2) * args.q_heads +
                (kv_head << group_log2) + (row & ((1 << group_log2) - 1))) *
               D;
    }

    __device__ __forceinline__ const __nv_bfloat16* queries() const {
        if constexpr (Step) {
            return step.row.q;
        } else {
            return args.q;
        }
    }

    // The lane's values of a row of Q: dims 16c + 4 tig and the three after it of the warp's.
    __device__ __forceinline__ void query(int row, float (&q)[Shape::Chunks][4]) const {
        const bool some          = live(row);
        const __nv_bfloat16* src = queries() + head_of(row) + half * 256 + 4 * tig;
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
        // nvcc 13.4 orders a kernel's instructions by how the key is written, here and in clear.
        // Over E4M3 rows a sliding layer's call takes 3 to 7 % longer through key_of (RTX 4060 Ti
        // and 4090), over int8 rows a full layer's takes 0.4 to 0.9 % longer without it (RTX 3060
        // and 3090).
        int key = 0;
        if constexpr (kGemma4RowInt8) {
            key = key_of(tile) + my_key;
        } else {
            key = tile * Shape::Keys + my_key;
        }
        Gemma4PromptRow row;
        row.own  = !Shape::Cuts && key >= own_from;
        row.seen = key >= seen_lo && key <= seen_hi;
        if (table != nullptr && (Step || !row.own)) {
            // The table may end with the call's keys; a prompt's tiles do not cross a page.
            row.at = plane + static_cast<unsigned>(
                                 gemma4_kv_page_slot(table, Step ? min(key, seen_hi) : key));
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
        if (!copies) { return; }
#pragma unroll
        for (int i = 0; i < Shape::KeyCopies; ++i) {
            const int chunk = my_chunk + i * Shape::KeyThreads;
            const int place = Shape::KeyThreads == 8 ? (((my_chunk ^ my_key) & 7) << 4) + i * 128
                                                     : (chunk ^ (my_key & 7)) << 4;
            gemma4_copy16(to + place, from + i * Shape::KeyThreads * 16, bytes);
        }
    }

    // Asks the L2 for the chunks that copy_codes will load.
    __device__ __forceinline__ void ask_codes(const std::uint8_t* from, bool seen) const {
        if (!copies || !seen || (my_chunk & 1) != 0) { return; }
#pragma unroll
        for (int i = 0; i < Shape::KeyCopies; ++i) {
            gemma4_ask(from + i * Shape::KeyThreads * 16);
        }
    }

    __device__ __forceinline__ void stage_keys(const Gemma4PromptRow& row, int tile) const {
        copy_codes(my_place + Shape::KeysAt + tile % Shape::KeyTiles * Shape::Codes,
                   codes_of(row, args.cache_k, args.call_k), row.seen ? 16 : 0);
    }

    __device__ __forceinline__ void stage_values(const std::uint8_t* from, bool seen,
                                                 int tile) const {
        copy_codes(my_place + Shape::ValuesAt + tile % Shape::ValueTiles * Shape::Codes, from,
                   seen ? 16 : 0);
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
        return Shape::Line ? at ^ (i << 4) : (at ^ ((i >> 1) << 4)) + (i & 1) * 128;
    }

    static __device__ __forceinline__ constexpr int chunk_of(int i) {
        return Shape::Line ? i : (i >> 1) + (i & 1) * 8;
    }

    // Writes the lane's part of an output row: `value(c, i)` is dim 16c + i of `Chunks` chunks,
    // from chunk `first` of the half on, for the lane's column, 4 tig + i.
    template <int Chunks, typename Value>
    __device__ __forceinline__ void write(int row, int first, const Value& value) const {
        __nv_bfloat16* const to = args.out + head_of(row) + half * 256 + first * 16 + 4 * tig;
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            store_vec(to + 16 * c, make_uint2(pack_bf16x2(value(c, 0), value(c, 1)),
                                              pack_bf16x2(value(c, 2), value(c, 3))));
        }
    }
};

// The codes and scales of the tiles a CTA has in shared memory, laid out as `Tile` has them.
template <typename Tile, typename Walk>
struct Gemma4PromptCopies {
    const Walk& walk;
    unsigned char* smem;
    unsigned base; // smem as an address

    // Sends for the scales of a tile's keys; a tile's stay longer than its codes, so there is room
    // for four.
    __device__ __forceinline__ void send_scale(int at, const float* from, bool seen,
                                               int tile) const {
        if (walk.copies && walk.my_chunk == 0) {
            gemma4_copy4(base + at + ((tile & 3) * Tile::Keys + walk.my_key) * 4, from,
                         seen ? 4 : 0);
        }
    }

    __device__ __forceinline__ void send_keys(const Gemma4PromptRow& row, int tile) const {
        walk.stage_keys(row, tile);
        send_scale(Tile::KeyScalesAt, walk.key_scale(row), row.seen, tile);
    }

    // Where the lane finds the scales of its first key of a tile, and the codes.
    __device__ __forceinline__ const float* scale(int at, int tile) const {
        return reinterpret_cast<const float*>(smem + at) + (tile & 3) * Tile::Keys + 2 * walk.tig;
    }

    __device__ __forceinline__ unsigned keys(int tile) const {
        return base + Tile::KeysAt + walk.keys_at() + tile % Tile::KeyTiles * Tile::Codes;
    }

    __device__ __forceinline__ unsigned values(int tile) const {
        return base + Tile::ValuesAt + walk.values_at() + tile % Tile::ValueTiles * Tile::Codes;
    }
};

// The copies of a line (Gemma4PromptShape::Line): the thread's rows of the tile in hand and of
// those around it. The scales of a tile come with its keys.
template <typename Copies>
struct Gemma4PromptFeed {
    const Copies& at;
    Gemma4PromptRow before{}, now, next{};

    __device__ __forceinline__ explicit Gemma4PromptFeed(const Copies& copies)
        : at(copies), now(send_keys(copies.walk.tile0)) {
        cp_commit();
        if (at.walk.tile0 + 1 < at.walk.tiles) { next = send_keys(at.walk.tile0 + 1); }
        cp_commit();
    }

    // Runs the line: `work_on(p)` after barrier p, when the keys of tile p are there and the values
    // of p - 2.
    template <typename Work>
    __device__ __forceinline__ void run(const Work& work_on) {
        const int tile0 = at.walk.tile0, tiles = at.walk.tiles;
        if constexpr (Copies::Tile::Held) {
            hold(work_on, tile0, tiles);
            return;
        }
#pragma unroll 1
        for (int tile = tile0; tile < tiles + 2; ++tile) {
            cp_wait<1>();
            gemma4_meet();
            if constexpr (Copies::Tile::ValueTiles == 3) {
                if (tile < tiles) { send_values(now, tile); }
            } else {
                if (tile > tile0 && tile <= tiles) { send_values(before, tile - 1); }
                cp_commit(); // these have one step to come, the keys two
                before = now;
            }
            now = next;
            if (tile + 2 < tiles) { next = send_keys(tile + 2); }
            cp_commit();
            work_on(tile);
        }
    }

private:
    // The same with a tile of each (Held): what the step reads comes in place of what the last one
    // did, once all have met.
    template <typename Work>
    __device__ __forceinline__ void hold(const Work& work_on, int tile0, int tiles) {
        const Gemma4AttentionArgs& args = at.walk.args;
        Gemma4PromptRow folded{}; // the row of the tile before `before`
#pragma unroll 1
        for (int tile = tile0; tile < tiles + 2; ++tile) {
            gemma4_meet();
            if (at.walk.copies) {
                if (tile < tiles) { land_keys(now, tile); }
                if (tile >= tile0 + 2) { send_values(folded, tile - 2); }
            }
            gemma4_meet();
            if (at.walk.copies) {
                if (tile + 1 < tiles) {
                    at.walk.ask_codes(at.walk.codes_of(next, args.cache_k, args.call_k), next.seen);
                }
                if (tile > tile0) {
                    at.walk.ask_codes(at.walk.codes_of(before, args.cache_v, args.call_v),
                                      before.seen);
                }
                folded = before;
                before = now;
                now    = next;
                if (tile + 2 < tiles) { next = at.walk.find(tile + 2); }
            }
            work_on(tile);
        }
    }

    __device__ __forceinline__ void land_keys(const Gemma4PromptRow& row, int tile) const {
        at.send_keys(row, tile);
        at.send_scale(Copies::Tile::ValueScalesAt, at.walk.value_scale(row), row.seen, tile);
    }

    __device__ __forceinline__ Gemma4PromptRow send_keys(int tile) const {
        if (!at.walk.copies) { return {}; }
        const Gemma4PromptRow row = at.walk.find(tile);
        if constexpr (Copies::Tile::Held) { return row; }
        at.send_keys(row, tile);
        at.send_scale(Copies::Tile::ValueScalesAt, at.walk.value_scale(row), row.seen, tile);
        return row;
    }

    __device__ __forceinline__ void send_values(const Gemma4PromptRow& row, int tile) const {
        const Gemma4AttentionArgs& args = at.walk.args;
        at.walk.stage_values(at.walk.codes_of(row, args.cache_v, args.call_v), row.seen, tile);
    }
};

// What the tiles so far have left of the weights P of `Rows` of a lane's rows: their sum, over the
// scales of V, and the exponent of the largest. The sums are in units of 2^unit(exponent).
template <int Rows>
struct Gemma4PromptTotal {
    // From sm_120 on the MMA adds codes of the weights in the sums' unit. That is the largest
    // weight so far itself, no matter how often it grows: whatever weighs the most is a code.
    static constexpr bool Coded = kGemma4BuildArch >= 120;
    // Before, the codes are in a unit of their tile's, and the sums' only keeps them in FP32's
    // range: a power of 2^32, which seldom changes.
    static constexpr float Step = 32.0f;

    float sum[Rows];
    float exponent[Rows]; // before sm_120 rounded up

    // The exponent with a tile whose largest weight is 2^most.
    static __device__ __forceinline__ float grown(float exponent, float most) {
        return fmaxf(exponent, Coded ? most : ceilf(most));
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
        for (int r = 0; r < Rows; ++r) {
            sum[r]      = 0.0f;
            exponent[r] = -1e30f;
        }
    }
};

// The sums so far of V by those weights for the lane's rows, gid and gid + 8 of the warp's:
// acc[2c + i] is dim 16c + 2 gid + i of the warp's chunks, two rows by two columns.
template <int Chunks>
struct Gemma4PromptSums {
    static constexpr int Quads = 2 * Chunks;
    float acc[Quads][4];

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int n = 0; n < Quads; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }
    }

    // Takes them from one unit to another, for every row of the warp that needs it.
    __device__ __forceinline__ void change_unit(const float (&was)[2], const float (&now)[2]) {
        const float step[2] = {exp2_approx(was[0] - now[0]), exp2_approx(was[1] - now[1])};
#pragma unroll
        for (int n = 0; n < Quads; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[n][i] *= step[i >> 1]; }
        }
    }
};

// Writes the outputs of the lane's rows, `Chunks` chunks from `first` on: `sum(n, i)` of V as in
// Gemma4PromptSums::acc over the sum of the weights.
template <int Chunks, typename Walk, typename Sum>
__device__ __forceinline__ void gemma4_prompt_write(const Walk& walk, int first,
                                                    const float (&weights)[2], const Sum& sum) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row      = walk.warp_row + walk.gid + 8 * r;
        const float weight = 1.0f / warp_sum<4>(weights[r]);
        if (!walk.live(row)) { continue; }
        // + 0: a sum of -0 is the same as one of 0.
        walk.template write<Chunks>(row, first, [&](int c, int i) {
            return __fmaf_rn(sum(2 * c + (i & 1), 2 * r + (i >> 1)), weight, 0.0f);
        });
    }
}

// Leaves the sums of a split of a decode call where gemma4_attention_combine_kernel finds them, as
// gemma4_attention_kernel does: `sum(n, i)` of V, the weights' and log2 of the unit they are in.
template <int Chunks, typename Walk, typename Sum>
__device__ __forceinline__ void
gemma4_step_leave(const Walk& walk, int first, const Gemma4PromptTotal<2>& total, const Sum& sum) {
    const Gemma4AttentionArgs& args = walk.args;
    const int rows                  = walk.tokens << walk.group_log2;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row      = walk.warp_row + walk.gid + 8 * r;
        const float weight = warp_sum<4>(total.sum[r]);
        if (!walk.live(row)) { continue; }
        const std::int64_t at =
            static_cast<std::int64_t>(walk.step.split * args.kv_heads + walk.kv_head) * rows + row;
        float* const to = walk.step.row.partial_acc + at * Walk::Shape::Dims + walk.half * 256 +
                          first * 16 + 4 * walk.tig;
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            store_vec(to + 16 * c, make_float4(sum(2 * c, 2 * r), sum(2 * c + 1, 2 * r),
                                               sum(2 * c, 2 * r + 1), sum(2 * c + 1, 2 * r + 1)));
        }
        if (walk.half == 0 && first == 0 && walk.tig == 0) {
            walk.step.row.partial_m[at] =
                weight > 0.0f ? Gemma4PromptTotal<2>::unit(total.exponent[r]) : -CUDART_INF_F;
            walk.step.row.partial_l[at] = weight;
        }
    }
}

// The sums of a key block, those of V rounded to FP16, two to a register. Blocks are joined in this
// form alone, in the order of the text, and the joined sums are rounded to it again: what a row
// gets depends neither on who summed which block nor on where the sums waited.
//
// In memory a lane of an item's Folders has a vector a chunk of its half, then one for the rest.
// `Chunks` of them are here, from `first` on.
template <int Chunks>
struct Gemma4PromptBlockSums {
    using Total                = Gemma4PromptTotal<2>;
    static constexpr int Quads = Gemma4PromptSums<Chunks>::Quads;
    static constexpr int Last  = kGemma4PromptSumVectors - 1; // the vector after the chunks'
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
        if constexpr (Total::Coded) {
            return 0x1p-21f;
        } else {
            return exp2_approx_ftz(__fsub_rn(Total::unit(exponent), exponent));
        }
    }

    // Rounds the sums. A kernel has no registers beside its 128 in FP32: clear those before others
    // come in.
    __device__ __forceinline__ void round(const Gemma4PromptSums<Chunks>& of, const Total& total) {
        const float by[2] = {down(total.exponent[0]), down(total.exponent[1])};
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
            sum[r]      = __fmul_rn(total.sum[r], by[r]);
            exponent[r] = total.exponent[r];
        }
    }

    // Vector n of the lane lies at at[n * step].
    __device__ __forceinline__ void store(float4* at, int step, int first = 0) const {
#pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            store_vec(at + (first + n) * step,
                      make_uint4(v[2 * n][0], v[2 * n][1], v[2 * n + 1][0], v[2 * n + 1][1]));
        }
        if (first == 0) {
            store_vec(at + Last * step, make_float4(sum[0], sum[1], exponent[0], exponent[1]));
        }
    }

    __device__ __forceinline__ void load(const float4* at, int step) {
        static_assert(Chunks == Last);
        uint4 x[Chunks];
#pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            x[n] = load_vec<uint4>(reinterpret_cast<const uint4*>(at) + n * step);
        }
        const float4 of = load_vec<float4>(at + Last * step);
#pragma unroll
        for (int n = 0; n < Chunks; ++n) {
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
    __device__ __forceinline__ void write(const Walk& walk, int first = 0) const {
        gemma4_prompt_write<Chunks>(walk, first, sum, [&](int n, int i) {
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

// Where the sums of a part's key blocks go, of the warp's slice from chunk `first` on. A kernel
// that walks over more than one (Sweep) is another than one that has a single block.
template <int D, int R, bool Sweep>
struct Gemma4PromptBlocks {
    using Shape                = Gemma4PromptShape<D, R>;
    using Sums                 = Gemma4PromptSums<Shape::Slice>;
    using Total                = Gemma4PromptTotal<2>;
    using Block                = Gemma4PromptBlockSums<Shape::Slice>;
    static constexpr int Lanes = Shape::SumLanes;
    static constexpr int Slot  = kGemma4PromptSumVectors * Lanes; // vectors of an item's sums
    static_assert(!Sweep || (Shape::Cuts && !Shape::Line));

    const Gemma4PromptWork& work;
    const Gemma4PromptPart& part;
    const Gemma4PromptWalk<D, R>& walk;
    const int first = 0;

    // Whether a block of a sweep ends before `tile`, which is not past its last.
    __device__ __forceinline__ bool turns(int tile) const {
        return Sweep && tile > walk.tile0 && tile % kGemma4PromptBlockTiles == 0;
    }

    // Leaves the sums of the block that ends before `tile`, those of the blocks before it joined.
    __device__ __forceinline__ void leave(const Sums& sums, const Total& total, int tile) const {
        Block block;
        block.round(sums, total);
        if (tile > walk.tile0 + kGemma4PromptBlockTiles) { block.follow(waiting()); }
        block.store(state(), Lanes);
    }

    // After the last tile: a part of the tail leaves its sums to the merge, a sweep writes its
    // rows.
    __device__ __forceinline__ void end(const Sums& sums, const Total& total) const {
        if constexpr (Shape::Cuts) {
            Block block;
            block.round(sums, total);
            if constexpr (Sweep) {
                if (walk.tiles > walk.tile0 + kGemma4PromptBlockTiles) { block.follow(waiting()); }
            }
            if (part.slot >= 0) {
                block.store(work.sums + part.slot * Slot + lane(), Lanes, first);
            } else {
                block.write(walk, first);
            }
        } else {
            gemma4_prompt_write<Shape::Slice>(walk, first, total.sum,
                                              [&](int n, int i) { return sums.acc[n][i]; });
        }
    }

private:
    // The thread's among the item's.
    __device__ __forceinline__ int lane() const { return walk.warp * 32 + walk.lane; }

    // The sums of a sweep's blocks before the one in hand.
    __device__ __forceinline__ float4* state() const {
        return work.states + part.item * Slot + lane();
    }

    __device__ __forceinline__ Block waiting() const {
        Block before;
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
    detail::Gemma4PromptBlockSums<Shape::Chunks> sums;
    if (first > 0) { sums.load(state, Shape::SumLanes); }
#pragma unroll 1
    for (int b = first; b < end; ++b) {
        detail::Gemma4PromptBlockSums<Shape::Chunks> next;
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
