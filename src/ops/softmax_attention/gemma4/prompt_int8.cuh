#pragma once

// The prompt kernel of Gemma 4's int8 rows from sm_75 to sm_88 (which calls take it: prompt.h),
// heads of 256 and 512. Integer products and sums alone:
//
//   scores   Q in int8 codes of its row's largest value, by K's codes: exact int32 sums.
//   weights  P by the key's V scale in eight bits of its tile's largest, by V's codes. A tile's
//            int32 sums join the row's FP32 ones in key order. The row's sum runs over the rounded
//            weights, so a row whose weight sits on one key returns that key's value, up to the
//            rounding of its sums (prompt_tile.cuh `blocks`).
//   bytes    A tile is 32 keys cut by their place in the text. A row's bytes depend on the row and
//            its keys alone, whatever call it comes in and whatever board runs it: the boards'
//            approximate units answer alike, bit for bit (sm_75 to sm_89, over every input).
//
// The rows, the keys, the copies and the blocks of a full layer's keys are prompt_walk.cuh's.
//
// gemma4_int8_prompt_kernel has items of 64 rows. Of two warps that share 16 rows each turns the
// scores of eight into weights for both. Between two barriers a warp sends for the values of tile p
// and the keys of p + 1, folds the values of p - 1 in, scores tile p and turns the scores into
// weights; the other half of the warps scores first. So one warp of a scheduler has matrix products
// to run while the other turns scores into weights or waits for its copies. The kernel is short of
// registers, not of products: 128 of a lane's 255 hold the rows' sums. Its build option
// (sources.cmake) keeps ptxas from hoisting loads over them.
//
// gemma4_int8_prompt_line_kernel has items of 16 rows, whose warps are the stages of a line
// (prompt.cuh). A decode call runs on it too, over splits of its keys as gemma4_attention_kernel's
// are: that one widens every code before it multiplies, and a tile of 32 keys takes it five times
// as long. The splits follow the board's SMs and the call's batch rows (gemma4_step_splits), and so
// do the last bits of what a decode call gives.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/prompt_walk.cuh"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninferno::ops {

// What a CTA of 64 rows has in shared memory.
template <int D, int R>
struct Gemma4Int8PromptTile : Gemma4PromptShape<D, R> {
    using Shape = Gemma4PromptShape<D, R>;
    // Of two tiles the scales, 16 bytes for two keys and 4 a key, and the weights, 32 bytes a lane
    // for a warp's 16 rows; the scores a warp has for its other half; and what a product's sums
    // start from, four times.
    static constexpr int ScalesAt   = Shape::Staged;
    static constexpr int InversesAt = ScalesAt + 2 * Shape::Keys * 8;
    static constexpr int WeightsAt  = InversesAt + 2 * Shape::Keys * 4;
    static constexpr int ScoresAt   = WeightsAt + 2 * R / 16 * 32 * 32;
    static constexpr int StartAt    = ScoresAt + (Shape::Halves > 1 ? Shape::Folders * 32 * 32 : 0);
    static constexpr int Bytes      = StartAt + 16;
};

// And one of 16: of four tiles the scales, 4 bytes a key; of two the scores, a half's of 16 rows in
// int32, and the weights, 32 bytes a lane.
template <int D>
struct Gemma4Int8PromptTile<D, kGemma4PromptNarrowRows>
    : Gemma4PromptShape<D, kGemma4PromptNarrowRows> {
    using Shape                        = Gemma4PromptShape<D, kGemma4PromptNarrowRows>;
    static constexpr int KeyScalesAt   = Shape::Staged;
    static constexpr int ValueScalesAt = KeyScalesAt + 4 * Shape::Keys * 4;
    static constexpr int ScoresAt      = ValueScalesAt + 4 * Shape::Keys * 4;
    static constexpr int HalfScores    = 16 * Shape::Keys * 4;
    static constexpr int WeightsAt     = ScoresAt + 2 * Shape::Halves * HalfScores;
    static constexpr int StartAt       = WeightsAt + 2 * 32 * 32;
    static constexpr int Bytes         = StartAt + 16;
};

namespace detail {

// Int8 products of 16 rows by 8 columns over 32 values, summed from `start`.
template <bool UnsignedRows>
__device__ __forceinline__ void gemma4_mma_int8(int (&c)[4], const int (&start)[4],
                                                const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if NINFERNO_SM75_MMA
    // Rows g and g + 8, each by the two halves of the 32 values (ops/common/mma.cuh).
    const auto half = [](int& c0, int& c1, int s0, int s1, unsigned x, unsigned y) {
        if constexpr (UnsignedRows) {
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, "
                         "{%4,%5};\n"
                         : "=r"(c0), "=r"(c1)
                         : "r"(x), "r"(y), "r"(s0), "r"(s1));
        } else {
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, "
                         "{%4,%5};\n"
                         : "=r"(c0), "=r"(c1)
                         : "r"(x), "r"(y), "r"(s0), "r"(s1));
        }
    };
    half(c[0], c[1], start[0], start[1], a[0], b0);
    half(c[0], c[1], c[0], c[1], a[2], b1);
    half(c[2], c[3], start[2], start[3], a[1], b0);
    half(c[2], c[3], c[2], c[3], a[3], b1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (UnsignedRows) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, "
                     "{%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                     : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(start[0]),
                       "r"(start[1]), "r"(start[2]), "r"(start[3]));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, "
                     "{%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                     : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(start[0]),
                       "r"(start[1]), "r"(start[2]), "r"(start[3]));
    }
#endif
}

// 2^23 + 2^20: an FP32 number whose lowest bit is one, so int32 sums that start from its bits read
// as the number plus the sum. Thirty-two keys give 32 x 255 x 127 < 2^20 either way.
inline constexpr unsigned kGemma4StartBits = 0x4b100000u;
inline constexpr float kGemma4Start        = 9437184.0f;

inline constexpr float kGemma4Round =
    12582912.0f; // 1.5 x 2^23: x + it has round(x) in its low bits

// The low bytes of four FP32 numbers' bits.
__device__ __forceinline__ unsigned gemma4_low_bytes(float a, float b, float c, float d) {
    return __byte_perm(__byte_perm(__float_as_uint(a), __float_as_uint(b), 0x0040),
                       __byte_perm(__float_as_uint(c), __float_as_uint(d), 0x0040), 0x5410);
}

// A barrier of the two warps of a pair.
__device__ __forceinline__ void gemma4_meet_half(unsigned pair) {
    asm volatile("barrier.cta.sync %0, 64;\n" ::"r"(pair + 1) : "memory");
}

// The Q of the lane's rows, dims 16c + 4 tig + i of the warp's, and the largest value of each: rows
// gid and gid + 8 of the warp's, `flip` 1: the other way round.
struct Gemma4Int8Query {
    static constexpr int Chunks = 16;
    float q[2][Chunks][4];
    float most[2];

    template <typename Walk>
    __device__ __forceinline__ Gemma4Int8Query(const Walk& walk, int flip) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            walk.query(walk.warp_row + walk.gid + 8 * (r ^ flip), q[r]);
            most[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4 * Chunks; ++i) {
                most[r] = fmaxf(most[r], fabsf(q[r][i >> 2][i & 3]));
            }
            most[r] = warp_max<4>(most[r]);
        }
    }
};

// What turns a score into an exponent of two, for a row whose largest value is `most`.
__device__ __forceinline__ float gemma4_int8_unit(float scale_log2, float most) {
    return __fmul_rn(__fmul_rn(scale_log2, fmaxf(most, 1e-30f)), 1.0f / 127.0f);
}

// The codes of those rows as the MMA reads them, 32 dims a step.
struct Gemma4Int8Codes {
    static constexpr int Steps = Gemma4Int8Query::Chunks / 2;
    unsigned of[Steps][4];

    __device__ __forceinline__ void cut(const Gemma4Int8Query& from, int r, float most) {
        const float up = 127.0f / fmaxf(most, 1e-30f);
#pragma unroll
        for (int c = 0; c < Gemma4Int8Query::Chunks; ++c) {
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { x[i] = __fmaf_rn(from.q[r][c][i], up, kGemma4Round); }
            of[c >> 1][r + 2 * (c & 1)] = gemma4_low_bytes(x[0], x[1], x[2], x[3]);
        }
    }
};

// The scores of `Eights` times eight keys, whose codes the lane reads from `at` on, by 256 dims:
// s[n] has keys 8n + 2 tig and the next, of the lane's first row and then of the second.
template <typename Walk, int Eights>
__device__ __forceinline__ void gemma4_int8_score(const Gemma4Int8Codes& codes, unsigned at,
                                                  int (&s)[Eights][4]) {
#pragma unroll
    for (int i = 0; i < 4 * Eights; ++i) { s[i >> 2][i & 3] = 0; }
    unsigned x[2][Eights / 2][4];
    const auto fetch = [&](int k) {
#pragma unroll
        for (int u = 0; u < Eights / 2; ++u) {
            unsigned (&to)[4] = x[k & 1][u];
            ldmatrix_x4(to[0], to[1], to[2], to[3],
                        Walk::pair_place(at, k) + u * 16 * Walk::Shape::Dims);
        }
    };
    fetch(0);
#pragma unroll
    for (int k = 0; k < Gemma4Int8Codes::Steps; ++k) {
        if (k + 1 < Gemma4Int8Codes::Steps) { fetch(k + 1); }
#pragma unroll
        for (int n = 0; n < Eights; ++n) {
            const unsigned (&of)[4] = x[k & 1][n >> 1];
            gemma4_mma_int8<false>(s[n], s[n], codes.of[Walk::pair_of(k)], of[2 * (n & 1)],
                                   of[2 * (n & 1) + 1]);
        }
    }
}

// Of keys 8n + 2 tig and the next, their K scales, log2 of their V scales and one over those.
struct Gemma4Int8Scales {
    float k[2];
    float log2[2];
    float inverse[2];
};

// The weights of a tile's keys for a row.
struct Gemma4Int8Weights {
    unsigned codes[2]; // as the MMA reads them, a register a sixteen of keys
    float sum;         // of the codes over the V scales
    float most;        // log2 of the tile's largest weight
};

// Turns the scores of a tile into the weights of `Rows` of the lane's rows, whose numbers `row_of`
// gives: s[n][2r + j] is the score of key 8n + 2 tig + j over all dims. `leave` takes those of row
// r.
template <int Rows, typename Walk, typename RowOf, typename ScalesOf, typename Leave>
__device__ __forceinline__ void gemma4_int8_weigh(const Walk& walk, int tile, const RowOf& row_of,
                                                  const int (&s)[4][4], const ScalesOf& scales_of,
                                                  const float* unit, const Leave& leave) {
    const float NegInf = -CUDART_INF_F;
    float inverse[8];
    float p[Rows][8];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const Gemma4Int8Scales of = scales_of(n);
        inverse[2 * n]            = of.inverse[0];
        inverse[2 * n + 1]        = of.inverse[1];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                p[r][2 * n + j] = __fmaf_rn(__fmul_rn(static_cast<float>(s[n][2 * r + j]), of.k[j]),
                                            unit[r], of.log2[j]);
            }
        }
    }
    if constexpr (Walk::Beside) {
        if (!walk.clear(tile)) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const auto sees = walk.visible(row_of(r));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = walk.key_of(tile) + 8 * (i >> 1) + 2 * walk.tig + (i & 1);
                    if (!sees(key)) { p[r][i] = NegInf; }
                }
            }
        }
    } else if (!walk.clear(tile)) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int first = walk.first_key(row_of(r)), last = walk.last_key(row_of(r));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = tile * Walk::Shape::Keys + 8 * (i >> 1) + 2 * walk.tig + (i & 1);
                if (key < first || key > last) { p[r][i] = NegInf; }
            }
        }
    }
    float most[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        most[r] = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { most[r] = fmaxf(most[r], p[r][i]); }
        most[r] = warp_max<4>(most[r]);
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[r][i] = __fmaf_rn(exp2_approx_ftz(__fsub_rn(p[r][i], most[r])), 255.0f, kGemma4Round);
            sum     = __fmaf_rn(__fsub_rn(p[r][i], kGemma4Round), inverse[i], sum);
        }
        // A register has two keys of each of two eights.
        leave(r, Gemma4Int8Weights{{gemma4_low_bytes(p[r][0], p[r][1], p[r][2], p[r][3]),
                                    gemma4_low_bytes(p[r][4], p[r][5], p[r][6], p[r][7])},
                                   sum,
                                   most[r]});
    }
}

// A code is a 255th of its tile's largest weight, and half a million keys of 127 stay in FP16's
// range (Gemma4PromptBlockSums).
inline constexpr float kGemma4Int8Down = 0x1p-10f / 255.0f;

// Takes a tile's largest weights into the total. `was` and `now`: the units of the sums before the
// tile and with it. Returns whether any of the warp's changes.
template <int Rows>
__device__ __forceinline__ bool gemma4_int8_grow(Gemma4PromptTotal<Rows>& total,
                                                 const float (&most)[Rows], float (&was)[Rows],
                                                 float (&now)[Rows]) {
    bool grew = false;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        was[r]            = total.unit(total.exponent[r]);
        total.exponent[r] = total.grown(total.exponent[r], most[r]);
        now[r]            = total.unit(total.exponent[r]);
        grew              = grew || now[r] != was[r];
    }
    if (!__any_sync(0xffffffffu, grew)) { return false; }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        total.sum[r] = __fmul_rn(total.sum[r], exp2_approx_ftz(__fsub_rn(was[r], now[r])));
    }
    return true;
}

// Adds a tile's weights to row r of the total. Returns what takes the tile's sums to the unit
// `now`.
template <int Rows>
__device__ __forceinline__ float gemma4_int8_count(Gemma4PromptTotal<Rows>& total, int r, float sum,
                                                   float most, float now) {
    const float down = __fmul_rn(exp2_approx_ftz(__fsub_rn(most, now)), kGemma4Int8Down);
    total.sum[r]     = __fmaf_rn(sum, down, total.sum[r]);
    return down;
}

// The sums so far of V's codes by those of P. A product's come with kGemma4Start on top, and so do
// the rows': `extra` of it, which comes off every 32 tiles of the text, before it takes up the
// numbers' bits.
template <int Chunks>
struct Gemma4Int8Sums : Gemma4PromptSums<Chunks> {
    float extra[2];

    __device__ __forceinline__ void clear() {
        Gemma4PromptSums<Chunks>::clear();
        extra[0] = extra[1] = 0.0f;
    }

    __device__ __forceinline__ void settle() {
#pragma unroll
        for (int i = 0; i < 8 * Chunks; ++i) {
            float& at = this->acc[i >> 2][i & 3];
            at        = __fsub_rn(at, extra[(i & 3) >> 1]);
        }
        extra[0] = extra[1] = 0.0f;
    }

    __device__ __forceinline__ void change_unit(const float (&was)[2], const float (&now)[2]) {
        const float step[2] = {exp2_approx_ftz(__fsub_rn(was[0], now[0])),
                               exp2_approx_ftz(__fsub_rn(was[1], now[1]))};
#pragma unroll
        for (int i = 0; i < 8 * Chunks; ++i) {
            float& at = this->acc[i >> 2][i & 3];
            at        = __fmul_rn(at, step[(i & 3) >> 1]);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) { extra[r] = __fmul_rn(extra[r], step[r]); }
    }

    // Adds a tile's values, which the lane reads from `at` on, by their weights; `start`: what a
    // product's sums start from.
    template <typename Walk>
    __device__ __forceinline__ void add(int tile, unsigned at, const int (&start)[4],
                                        const unsigned (&weights)[4], const float (&down)[2]) {
#pragma unroll
        for (int r = 0; r < 2; ++r) { extra[r] = __fmaf_rn(kGemma4Start, down[r], extra[r]); }
        const auto load = [&](unsigned (&w)[4], int i) {
            ldmatrix_x4_t(w[0], w[1], w[2], w[3], Walk::chunk_place(at, i));
        };
        // The sums of two chunks are out at a time: one joins its row's while the next is on its
        // way.
        int o[2][2][4];
        const auto join = [&](int i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float& to = this->acc[2 * Walk::chunk_of(i) + (j >> 2)][j & 3];
                to = __fmaf_rn(__int_as_float(o[i & 1][j >> 2][j & 3]), down[(j & 3) >> 1], to);
            }
        };
        unsigned v[2][4];
        load(v[0], 0);
        load(v[1], 1);
#pragma unroll
        for (int i = 0; i < Chunks; ++i) { // a pair of dims lies in a halfword: the even, the odd
            unsigned (&w)[4]       = v[i & 1];
            const unsigned even[2] = {__byte_perm(w[0], w[1], 0x6420),
                                      __byte_perm(w[2], w[3], 0x6420)};
            const unsigned odd[2]  = {__byte_perm(w[0], w[1], 0x7531),
                                      __byte_perm(w[2], w[3], 0x7531)};
            if (i + 2 < Chunks) { load(w, i + 2); }
            if (i >= 2) { join(i - 2); }
            gemma4_mma_int8<true>(o[i & 1][0], start, weights, even[0], even[1]);
            gemma4_mma_int8<true>(o[i & 1][1], start, weights, odd[0], odd[1]);
        }
        join(Chunks - 2);
        join(Chunks - 1);
        if ((tile & 31) == 31) { settle(); }
    }
};

// What a product's sums start from, loaded from shared memory, not named: a constant ptxas would
// write into four registers a product.
struct Gemma4Int8Start {
    int of[4];

    static __device__ __forceinline__ void leave(unsigned char* at) {
        if (threadIdx.x == 0) {
            store_vec(at, make_uint4(kGemma4StartBits, kGemma4StartBits, kGemma4StartBits,
                                     kGemma4StartBits));
        }
    }

    __device__ __forceinline__ explicit Gemma4Int8Start(const unsigned char* at) {
        const uint4 x = load_vec<uint4>(at);
        of[0]         = static_cast<int>(x.x);
        of[1]         = static_cast<int>(x.y);
        of[2]         = static_cast<int>(x.z);
        of[3]         = static_cast<int>(x.w);
    }
};

} // namespace detail

// Sweep: a CTA may walk over more than one key block (Gemma4PromptBlocks).
template <int D, bool Sweep>
__launch_bounds__(Gemma4Int8PromptTile<D, kGemma4PromptItemRows>::Threads,
                  D == 256 ? 2 : 1) __global__
    void gemma4_int8_prompt_kernel(const Gemma4AttentionArgs args,
                                   const detail::Gemma4PromptWork work) {
    constexpr int R      = kGemma4PromptItemRows;
    using Tile           = Gemma4Int8PromptTile<D, R>;
    using Walk           = detail::Gemma4PromptWalk<D, R>;
    constexpr int Halves = Tile::Halves;
    constexpr int Keys   = Tile::Keys;
    constexpr int Mine   = 2 / Halves; // of a lane's two rows, those it turns into weights

    extern __shared__ __align__(1024) unsigned char gemma4_int8_prompt_smem[];
    unsigned char* const smem = gemma4_int8_prompt_smem;
    const unsigned base       = smem_addr(smem);

    const detail::Gemma4PromptPart part(work);
    const Walk walk(args, base, part.item, work.row_blocks, part.block);
    if (walk.tile0 >= walk.tiles) { return; } // a block past the item's keys
    const int warp = walk.warp, lane = walk.lane, tig = walk.tig;
    const int half  = walk.half;
    const int tile0 = walk.tile0, tiles = walk.tiles;

    // The lane's rows, in the second half the other way round: the first is one the warp weighs.
    const auto row_of = [&](int r) { return walk.warp_row + walk.gid + 8 * (r ^ half); };
    float unit[2];
    detail::Gemma4Int8Codes query;
    {
        detail::Gemma4Int8Query of(walk, half);
        if constexpr (Halves > 1) { // the largest value of the whole row
            float* const both = reinterpret_cast<float*>(smem) + walk.gid;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (tig == 0) { both[warp * 16 + 8 * (r ^ half)] = of.most[r]; }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int at = 8 * (r ^ half);
                of.most[r]   = fmaxf(both[(warp & ~1) * 16 + at], both[(warp | 1) * 16 + at]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            unit[r] = detail::gemma4_int8_unit(args.scale_log2, of.most[r]);
            query.cut(of, r, of.most[r]);
        }
        detail::Gemma4Int8Start::leave(smem + Tile::StartAt);
        __syncthreads();
    }
    const detail::Gemma4Int8Start start(smem + Tile::StartAt);

    // The scales of a tile's keys by twos: K's of both, log2 of V's of both; and one over V's.
    // One thread a key fetches them with the keys and turns them into these before the next
    // barrier.
    float* const scales     = reinterpret_cast<float*>(smem + Tile::ScalesAt);
    float* const inverses   = reinterpret_cast<float*>(smem + Tile::InversesAt);
    float fetched[2]        = {0.0f, 0.0f};
    const auto fetch_scales = [&](const detail::Gemma4PromptRow& row) {
        if (walk.my_chunk == 0) {
            fetched[0] = row.seen ? __ldg(walk.key_scale(row)) : 0.0f;
            fetched[1] = row.seen ? __ldg(walk.value_scale(row)) : 0.0f;
        }
    };
    const auto settle_scales = [&](int tile) {
        if (walk.my_chunk == 0) {
            const int key    = (tile & 1) * Keys + walk.my_key;
            const float v    = fmaxf(fetched[1], 1e-30f); // 0: a row nobody sees
            float* const two = scales + (key & ~1) * 2 + (key & 1);
            two[0]           = fetched[0];
            two[2]           = detail::gemma4_log2(v);
            inverses[key]    = detail::gemma4_rcp(v);
        }
    };
    // Sends for the values of a tile, whose row the thread has, and the keys of the next.
    const std::uint8_t* sent = nullptr; // Held: those values, which land with the keys
    bool sent_seen           = false;
    const auto stage         = [&](detail::Gemma4PromptRow& row, int tile) {
        const std::uint8_t* const values = walk.codes_of(row, args.cache_v, args.call_v);
        const bool seen                  = row.seen;
        row = walk.find(tile + 1); // past the last tile: a row nobody sees
        if constexpr (Tile::Held) {
            sent      = values;
            sent_seen = seen;
            walk.ask_codes(values, seen);
            walk.ask_codes(walk.codes_of(row, args.cache_k, args.call_k), row.seen);
        } else {
            walk.stage_values(values, seen, tile);
            walk.stage_keys(row, tile + 1);
        }
        fetch_scales(row);
        cp_commit();
    };
    // Meets the others where what was sent for is there.
    const auto arrive = [&](const detail::Gemma4PromptRow& row) {
        if constexpr (Tile::Held) {
            detail::gemma4_meet();
            if (sent != nullptr) { walk.stage_values(sent, sent_seen, 0); }
            walk.stage_keys(row, 0);
        }
        cp_wait<0>();
        detail::gemma4_meet();
    };

    const unsigned keys_at   = base + Tile::KeysAt + walk.keys_at();
    const unsigned values_at = base + Tile::ValuesAt + walk.values_at();
    uint4* const scores      = reinterpret_cast<uint4*>(smem + Tile::ScoresAt) + lane;
    // The weights of a warp's 16 rows as its lanes multiply by them, codes of rows gid and gid
    // + 8 twice; and, of both rows, the codes' sum over the V scales and log2 of the tile's
    // largest.
    uint4* const weights =
        reinterpret_cast<uint4*>(smem + Tile::WeightsAt) + warp / Halves * 64 + lane;
    const auto weights_at = [&](int tile, int part) {
        return weights + (tile & 1) * R / 16 * 64 + part * 32;
    };
    const auto weigh = [&](int tile) {
        int s[4][4];
        detail::gemma4_int8_score<Walk>(query, keys_at + (Tile::Held ? 0 : tile & 1) * Tile::Codes,
                                        s);
        if constexpr (Halves > 1) { // each half has sums for the rows of the other
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                store_vec(scores + (warp * 2 + u) * 32,
                          make_uint4(s[2 * u][2], s[2 * u][3], s[2 * u + 1][2], s[2 * u + 1][3]));
            }
            detail::gemma4_meet_half(warp >> 1);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 of = load_vec<uint4>(scores + ((warp ^ 1) * 2 + u) * 32);
                s[2 * u][0] += static_cast<int>(of.x);
                s[2 * u][1] += static_cast<int>(of.y);
                s[2 * u + 1][0] += static_cast<int>(of.z);
                s[2 * u + 1][1] += static_cast<int>(of.w);
            }
        }
        const float4* const by_two =
            reinterpret_cast<const float4*>(scales) + (tile & 1) * (Keys / 2) + tig;
        const float2* const over =
            reinterpret_cast<const float2*>(inverses) + (tile & 1) * (Keys / 2) + tig;
        const auto scales_of = [&](int n) {
            const float4 of  = load_vec<float4>(by_two + 4 * n);
            const float2 one = load_vec<float2>(over + 4 * n);
            return detail::Gemma4Int8Scales{{of.x, of.y}, {of.z, of.w}, {one.x, one.y}};
        };
        const auto leave = [&](int m, const detail::Gemma4Int8Weights& w) {
            unsigned* const codes = reinterpret_cast<unsigned*>(weights_at(tile, 0)) + (m ^ half);
            float* const units    = reinterpret_cast<float*>(weights_at(tile, 1)) + (m ^ half);
            codes[0]              = w.codes[0];
            codes[2]              = w.codes[1];
            units[0]              = w.sum;
            units[2]              = w.most;
        };
        detail::gemma4_int8_weigh<Mine>(walk, tile, row_of, s, scales_of, unit, leave);
    };

    detail::Gemma4Int8Sums<Tile::Slice> sums;
    detail::Gemma4PromptTotal<2> total;
    const auto clear = [&] {
        sums.clear();
        total.clear();
    };
    const auto fold = [&](int tile) {
        const uint4 codes         = load_vec<uint4>(weights_at(tile, 0));
        const float4 of           = load_vec<float4>(weights_at(tile, 1));
        const unsigned weights[4] = {codes.x, codes.y, codes.z, codes.w};
        const float most[2]       = {of.z, of.w};
        float was[2], now[2];
        if (detail::gemma4_int8_grow(total, most, was, now)) { sums.change_unit(was, now); }
        const float down[2] = {detail::gemma4_int8_count(total, 0, of.x, of.z, now[0]),
                               detail::gemma4_int8_count(total, 1, of.y, of.w, now[1])};
        sums.template add<Walk>(tile, values_at + (Tile::Held ? 0 : tile & 1) * Tile::Codes,
                                start.of, weights, down);
    };

    const detail::Gemma4PromptBlocks<D, R, Sweep> blocks{work, part, walk};
    detail::Gemma4PromptRow row = walk.find(tile0);
    if constexpr (!Tile::Held) { walk.stage_keys(row, tile0); }
    cp_commit();
    fetch_scales(row);
    settle_scales(tile0);
    clear();
    // After barrier p the keys of tile p are there, and the values and weights of p - 1. The late
    // half of the warps runs the same loop half a step ahead: it meets the others before it scores.
    const bool late = warp >= Tile::Warps / 2;
#pragma unroll 1
    for (int tile = late ? tile0 - 1 : tile0;; ++tile) {
        if (!late) {
            if (tile > tile0) { settle_scales(tile); }
            arrive(row);
        }
        if (tile >= tile0) {
            if (tile < tiles) { stage(row, tile); }
            if (tile > tile0) { fold(tile - 1); }
            if (tile == tiles) { break; }
        }
        if (late) {
            if (tile >= tile0) { settle_scales(tile + 1); }
            arrive(row);
        }
        // One half before a barrier, the other after it: one has work while the other waits for the
        // sums of the blocks before.
        if (blocks.turns(tile)) {
            sums.settle();
            blocks.leave(sums, total, tile);
            clear();
        }
        const int next = late ? tile + 1 : tile;
        if (next < tiles) { weigh(next); }
    }
    sums.settle();
    blocks.end(sums, total);
}

// Step: a split of a decode call, whose sums gemma4_attention_combine_kernel joins (`work` is
// empty).
template <int D, bool Step>
__launch_bounds__(Gemma4Int8PromptTile<D, kGemma4PromptNarrowRows>::Threads, 1) __global__
    void gemma4_int8_prompt_line_kernel(const Gemma4AttentionArgs args,
                                        const detail::Gemma4PromptWork work) {
    constexpr int R      = kGemma4PromptNarrowRows;
    using Tile           = Gemma4Int8PromptTile<D, R>;
    using Walk           = detail::Gemma4PromptWalk<D, R, Step>;
    using Stage          = detail::Gemma4PromptStage;
    constexpr int Halves = Tile::Halves;

    extern __shared__ __align__(1024) unsigned char gemma4_int8_prompt_line_smem[];
    unsigned char* const smem = gemma4_int8_prompt_line_smem;
    const unsigned base       = smem_addr(smem);
    const Stage stage(static_cast<int>(threadIdx.x) >> 5, Halves);
    const detail::Gemma4PromptPart part(work);
    const Walk walk = [&] {
        if constexpr (Step) {
            return Walk(args, base, detail::Gemma4StepPart(args, D), stage.half);
        } else {
            return Walk(args, base, part.item, work.row_blocks, part.block, stage.half);
        }
    }();
    if (walk.tile0 >= walk.tiles) { return; } // a block past the item's keys

    struct Places : detail::Gemma4PromptCopies<Tile, Walk> {
        using Tile = Gemma4Int8PromptTile<D, kGemma4PromptNarrowRows>;
    };

    const Places at{{walk, smem, base}};
    detail::Gemma4PromptFeed feed(at);
    const int tile0 = walk.tile0, tiles = walk.tiles;

    // The scores of a tile by a half of the dims for the lane's row `r`, 16 bytes for two eights of
    // keys; and before the first, the largest value of each row's half.
    const auto scores = [&](int tile, int half, int r) {
        return reinterpret_cast<uint4*>(smem + Tile::ScoresAt +
                                        ((tile & 1) * Halves + half) * Tile::HalfScores) +
               r * 64 + walk.lane;
    };
    float* const largest = reinterpret_cast<float*>(smem + Tile::ScoresAt) + walk.gid;
    const auto most_of   = [&](int r) {
        return Halves > 1 ? fmaxf(largest[8 * r], largest[16 + 8 * r]) : largest[8 * r];
    };
    // The weights of a tile, by lane: the codes of its first row and of its second; and of each the
    // sums' unit and what takes the tile's sums to it. After the last tile, where the next one's
    // scores would be, the sum and the exponent of each.
    const auto weights = [&](int tile) {
        return reinterpret_cast<float4*>(smem + Tile::WeightsAt) + (tile & 1) * 64 + walk.lane;
    };
    float4* const totals = reinterpret_cast<float4*>(scores(tiles, 0, 0));
    const auto one_row   = [&](float4* of) { return reinterpret_cast<float2*>(of) + stage.part; };

    detail::Gemma4Int8Start::leave(smem + Tile::StartAt);
    if (stage.kind == Stage::Score) {
        detail::Gemma4Int8Codes query;
        {
            const detail::Gemma4Int8Query of(walk, 0);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (walk.tig == 0) { largest[stage.half * 16 + 8 * r] = of.most[r]; }
            }
            detail::gemma4_meet();
#pragma unroll
            for (int r = 0; r < 2; ++r) { query.cut(of, r, most_of(r)); }
        }
        feed.run([&](int tile) {
            if (tile >= tiles) { return; }
            int s[2][4];
            detail::gemma4_int8_score<Walk>(query, at.keys(tile) + stage.part * 16 * D, s);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                store_vec(scores(tile, stage.half, r) + 32 * stage.part,
                          make_uint4(s[0][2 * r], s[0][2 * r + 1], s[1][2 * r], s[1][2 * r + 1]));
            }
        });
        return;
    }
    detail::gemma4_meet();
    if (stage.kind == Stage::Weigh) {
        const float unit = detail::gemma4_int8_unit(args.scale_log2, most_of(stage.part));
        detail::Gemma4PromptTotal<1> total;
        total.clear();
        feed.run([&](int tile) {
            const int of = tile - 1;
            if (of < tile0 || of >= tiles) { return; }
            int s[4][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 x = load_vec<uint4>(scores(of, 0, stage.part) + 32 * h);
                if constexpr (Halves > 1) {
                    const uint4 y = load_vec<uint4>(scores(of, 1, stage.part) + 32 * h);
                    x             = make_uint4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
                }
                s[2 * h][0]     = static_cast<int>(x.x);
                s[2 * h][1]     = static_cast<int>(x.y);
                s[2 * h + 1][0] = static_cast<int>(x.z);
                s[2 * h + 1][1] = static_cast<int>(x.w);
            }
            const float* const k_scales = at.scale(Tile::KeyScalesAt, of);
            const float* const v_scales = at.scale(Tile::ValueScalesAt, of);
            const auto scales_of        = [&](int n) {
                const float2 k = load_vec<float2>(k_scales + 8 * n);
                const float2 v = load_vec<float2>(v_scales + 8 * n);
                const float x = fmaxf(v.x, 1e-30f), y = fmaxf(v.y, 1e-30f); // 0: nobody sees it
                return detail::Gemma4Int8Scales{{k.x, k.y},
                                                       {detail::gemma4_log2(x), detail::gemma4_log2(y)},
                                                       {detail::gemma4_rcp(x), detail::gemma4_rcp(y)}};
            };
            const auto row_of = [&](int) { return walk.warp_row + walk.gid + 8 * stage.part; };
            const auto leave  = [&](int, const detail::Gemma4Int8Weights& w) {
                const float most[1] = {w.most};
                float was[1], now[1];
                detail::gemma4_int8_grow(total, most, was, now);
                const float down = detail::gemma4_int8_count(total, 0, w.sum, w.most, now[0]);
                store_vec(one_row(weights(of)), make_uint2(w.codes[0], w.codes[1]));
                store_vec(one_row(weights(of) + 32), make_float2(now[0], down));
            };
            detail::gemma4_int8_weigh<1>(walk, of, row_of, s, scales_of, &unit, leave);
            if (tile == tiles) {
                store_vec(one_row(totals), make_float2(total.sum[0], total.exponent[0]));
            }
        });
        return;
    }
    const detail::Gemma4Int8Start start(smem + Tile::StartAt);
    detail::Gemma4Int8Sums<Tile::Slice> sums;
    detail::Gemma4PromptTotal<2> total;
    sums.clear();
    total.clear();
    float unit[2]   = {total.unit(total.exponent[0]), total.unit(total.exponent[1])};
    const int first = stage.part * Tile::Slice; // of the warp's chunks in its half's
    feed.run([&](int tile) {
        const int of = tile - 2;
        if (of < tile0) { return; }
        const uint4 codes  = load_vec<uint4>(weights(of));
        const float4 to    = load_vec<float4>(weights(of) + 32);
        const float now[2] = {to.x, to.z}, down[2] = {to.y, to.w};
        if (__any_sync(0xffffffffu, now[0] != unit[0] || now[1] != unit[1])) {
            sums.change_unit(unit, now);
            unit[0] = now[0];
            unit[1] = now[1];
        }
        sums.template add<Walk>(of, at.values(of) + first * 16, start.of,
                                {codes.x, codes.z, codes.y, codes.w}, down);
    });
    sums.settle();
    const float4 all  = load_vec<float4>(totals);
    total.sum[0]      = all.x;
    total.exponent[0] = all.y;
    total.sum[1]      = all.z;
    total.exponent[1] = all.w;
    if constexpr (Step) {
        detail::gemma4_step_leave<Tile::Slice>(walk, first, total,
                                               [&](int n, int i) { return sums.acc[n][i]; });
    } else {
        detail::Gemma4PromptBlocks<D, R, false>{work, part, walk, first}.end(sums, total);
    }
}

} // namespace ninferno::ops
