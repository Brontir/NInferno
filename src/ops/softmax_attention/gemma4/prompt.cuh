#pragma once

// The prompt kernels of Gemma 4's FP8 rows from sm_89 (which calls take them: prompt.h), heads of
// 256 and 512. What they compute is prompt_tile.cuh's; here is who does it when. A CTA walks over
// its keys in tiles of 32, and between two barriers it gets one tile further.
//
// gemma4_prompt_kernel has items of 64 rows. A warp owns 16 of them (heads of 256), or two warps
// share them, half of the head dims each, and add their scores up (512). Between two barriers a
// warp scores tile p, sends for the values of p and the keys of p + 1, and folds the values of
// p - 1 in; the other half of the warps scores last. So one warp of a scheduler has matrix products
// to run while the other turns scores into weights or waits for its copies.
//
// gemma4_prompt_line_kernel has items of 16 rows, for a call of a few tokens that leaves most of
// the board idle. There one warp would do a tile's work in the time of four. Its warps are the
// stages of a line instead (Gemma4PromptStage): while some score tile p, others turn the scores of
// p - 1 into weights, and others fold the values of p - 2 in.

#include "ops/common/memory.cuh"
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/prompt_tile.cuh"
#include "ops/softmax_attention/gemma4/prompt_walk.cuh"

#include <cstdint>

namespace ninferno::ops {

// What a CTA has in shared memory.
template <int D, int R>
struct Gemma4PromptTile : Gemma4PromptShape<D, R> {
    using Shape = Gemma4PromptShape<D, R>;
    // The scales of a tile stay longer than its codes, so there are four of them; the scores of two
    // tiles, FP16 pairs as the lanes hold them; and in a line the weights of two, 32 bytes a lane.
    static constexpr int KeyScalesAt   = Shape::Staged;
    static constexpr int ValueScalesAt = KeyScalesAt + 4 * Shape::Keys * 4;
    static constexpr int ScoresAt      = ValueScalesAt + 4 * Shape::Keys * 4;
    static constexpr int WarpScores    = 16 * Shape::Keys * 2;
    static constexpr int WeightsAt     = ScoresAt + 2 * Shape::Folders * WarpScores;
    static constexpr int Bytes         = WeightsAt + (Shape::Line ? 2 * 32 * 32 : 0);
};

namespace detail {

// Where a lane finds the scales and the scores of a tile, and what waits in the scores' place while
// there are none.
template <int D, int R>
struct Gemma4PromptPlaces : Gemma4PromptCopies<Gemma4PromptTile<D, R>, Gemma4PromptWalk<D, R>> {
    using Tile = Gemma4PromptTile<D, R>;

    __device__ __forceinline__ Gemma4PromptScales scales(int tile) const {
        return {this->scale(Tile::KeyScalesAt, tile), this->scale(Tile::ValueScalesAt, tile)};
    }

    // By `folder`, one of the item's sixteens of rows by a half of the dims: of a lane's four
    // eights of keys two a vector, a row's of both side by side.
    __device__ __forceinline__ uint4* scores(int tile, int folder) const {
        return reinterpret_cast<uint4*>(this->smem + Tile::ScoresAt +
                                        ((tile & 1) * Tile::Folders + folder) * Tile::WarpScores) +
               this->walk.lane;
    }

    // Before the first tile, the squares of the lengths of the lane's rows: each half of the dims
    // leaves its own, and after a barrier the whole's are there.
    __device__ __forceinline__ void leave_squares(const float (&square)[2]) const {
        const auto& walk = this->walk;
        float* const at  = reinterpret_cast<float*>(this->smem + Tile::ScoresAt) + walk.warp * 16;
        if (walk.tig == 0) {
            at[walk.gid]     = square[0];
            at[walk.gid + 8] = square[1];
        }
    }

    __device__ __forceinline__ void whole_squares(float (&square)[2]) const {
        const auto& walk      = this->walk;
        const float* const at = reinterpret_cast<const float*>(this->smem + Tile::ScoresAt) +
                                (walk.warp - walk.half) * 16 + walk.gid;
        square[0] = Tile::Halves > 1 ? at[0] + at[16] : at[0];
        square[1] = Tile::Halves > 1 ? at[8] + at[24] : at[8];
    }
};

} // namespace detail

// Sweep: a CTA may walk over more than one key block (Gemma4PromptBlocks).
template <int D, bool Sweep>
__launch_bounds__(Gemma4PromptTile<D, kGemma4PromptItemRows>::Threads, D == 256 ? 2 : 1) __global__
    void gemma4_prompt_kernel(const Gemma4AttentionArgs args, const detail::Gemma4PromptWork work) {
    constexpr int R = kGemma4PromptItemRows;
    using Tile      = Gemma4PromptTile<D, R>;
    using Walk      = detail::Gemma4PromptWalk<D, R>;

    extern __shared__ __align__(1024) unsigned char gemma4_prompt_smem[];
    const unsigned base = smem_addr(gemma4_prompt_smem);
    const detail::Gemma4PromptPart part(work);
    const Walk walk(args, base, part.item, work.row_blocks, part.block);
    if (walk.tile0 >= walk.tiles) { return; } // a block past the item's keys
    const detail::Gemma4PromptPlaces<D, R> at{{walk, gemma4_prompt_smem, base}};
    const int tile0 = walk.tile0, tiles = walk.tiles;

    detail::Gemma4PromptRow row = walk.find(tile0);
    at.send_keys(row, tile0);
    cp_commit();
    // The values of a tile, whose row the thread has, and the keys of the next.
    const auto send = [&](int tile) {
        const std::uint8_t* const values = walk.codes_of(row, args.cache_v, args.call_v);
        const float* const value_scales  = walk.value_scale(row);
        const bool seen                  = row.seen;
        row = walk.find(tile + 1); // past the last tile: a row nobody sees
        walk.stage_values(values, seen, tile);
        at.send_scale(Tile::ValueScalesAt, value_scales, seen, tile);
        at.send_keys(row, tile + 1);
        cp_commit();
    };

    float unit[2]; // what turns a sum of codes into an exponent of two
    detail::Gemma4PromptDigits digits;
    {
        detail::Gemma4PromptQuery query(walk);
        if constexpr (Tile::Halves > 1) {
            at.leave_squares(query.square);
            __syncthreads();
            at.whole_squares(query.square);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float up = detail::gemma4_prompt_up<D>(query.square[r]);
            unit[r]        = args.scale_log2 / up;
            digits.cut(query, r, up);
        }
    }

    const auto score = [&](int tile) {
        unsigned s[4][2];
        detail::gemma4_prompt_score<Walk>(digits, at.keys(tile), s);
        uint4* const to = at.scores(tile, walk.warp);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            to[32 * h] = make_uint4(s[2 * h][0], s[2 * h + 1][0], s[2 * h][1], s[2 * h + 1][1]);
        }
    };
    detail::Gemma4PromptSums<Tile::Slice> sums;
    detail::Gemma4PromptTotal<2> total;
    const auto clear = [&] {
        sums.clear();
        total.clear();
    };
    const auto fold = [&]<bool Masked>(int tile) {
        unsigned s[4][2]; // as `score` left them; of two halves the sum, the same in both warps
        const uint4* const from = at.scores(tile, walk.warp - walk.half);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 of = from[32 * h];
            if constexpr (Tile::Halves > 1) {
                const uint4 its = from[64 + 32 * h];
                of              = make_uint4(
                    detail::gemma4_hadd2(of.x, its.x), detail::gemma4_hadd2(of.y, its.y),
                    detail::gemma4_hadd2(of.z, its.z), detail::gemma4_hadd2(of.w, its.w));
            }
            s[2 * h][0]     = of.x;
            s[2 * h + 1][0] = of.y;
            s[2 * h][1]     = of.z;
            s[2 * h + 1][1] = of.w;
        }
        const detail::Gemma4PromptScales scales = at.scales(tile);
        const float was[2] = {total.unit(total.exponent[0]), total.unit(total.exponent[1])};
        detail::Gemma4PromptWeights<2> w;
        w.template score<Masked>(walk, tile, 0, s, scales, unit);
        if (w.grow(total)) { sums.change_unit(was, w.unit); }
        w.code(scales, total);
        detail::gemma4_prompt_add<Walk>(sums, at.values(tile), w.codes, w.down);
    };

    const detail::Gemma4PromptBlocks<D, R, Sweep> blocks{work, part, walk};
    clear();
    // After barrier p the keys of tile p are there, and the values of p - 1. The late half of the
    // warps runs the same loop half a step ahead: it meets the others before it scores.
    const bool late = walk.warp >= Tile::Warps / 2;
#pragma unroll 1
    for (int tile = late ? tile0 - 1 : tile0;; ++tile) {
        if (!late) {
            cp_wait<0>();
            detail::gemma4_meet();
        }
        if (tile >= tile0) {
            if (tile < tiles) { send(tile); }
            if (tile > tile0) {
                if (walk.clear(tile - 1)) {
                    fold.template operator()<false>(tile - 1);
                } else {
                    fold.template operator()<true>(tile - 1);
                }
            }
            if (tile == tiles) { break; }
        }
        if (late) {
            cp_wait<0>();
            detail::gemma4_meet();
        }
        // One half before a barrier, the other after it: one has work while the other waits for the
        // sums of the blocks before.
        if (blocks.turns(tile)) {
            blocks.leave(sums, total, tile);
            clear();
        }
        const int next = late ? tile + 1 : tile;
        if (next < tiles) { score(next); }
    }
    blocks.end(sums, total);
}

template <int D>
__launch_bounds__(Gemma4PromptTile<D, kGemma4PromptNarrowRows>::Threads, 1) __global__
    void gemma4_prompt_line_kernel(const Gemma4AttentionArgs args,
                                   const detail::Gemma4PromptWork work) {
    constexpr int R = kGemma4PromptNarrowRows;
    using Tile      = Gemma4PromptTile<D, R>;
    using Walk      = detail::Gemma4PromptWalk<D, R>;
    using Stage     = detail::Gemma4PromptStage;

    extern __shared__ __align__(1024) unsigned char gemma4_prompt_line_smem[];
    unsigned char* const smem = gemma4_prompt_line_smem;
    const unsigned base       = smem_addr(smem);
    const Stage stage(static_cast<int>(threadIdx.x) >> 5, Tile::Halves);
    const detail::Gemma4PromptPart part(work);
    const Walk walk(args, base, part.item, work.row_blocks, part.block, stage.half);
    if (walk.tile0 >= walk.tiles) { return; } // a block past the item's keys
    const detail::Gemma4PromptPlaces<D, R> at{{walk, smem, base}};
    detail::Gemma4PromptFeed feed(at);
    const int tile0 = walk.tile0, tiles = walk.tiles;

    // The weights of a tile, by lane: the codes of its first row and of its second; and of each the
    // sums' unit and what takes the tile's sums to it. After the last tile, where the next one's
    // scores would be, the sum and the exponent of each.
    const auto weights = [&](int tile) {
        return reinterpret_cast<float4*>(smem + Tile::WeightsAt) + (tile & 1) * 64 + walk.lane;
    };
    float4* const totals = reinterpret_cast<float4*>(at.scores(tiles, 0));
    const auto one_row   = [&](float4* of) { return reinterpret_cast<float2*>(of) + stage.part; };

    if (stage.kind == Stage::Score) {
        detail::Gemma4PromptDigits digits;
        {
            detail::Gemma4PromptQuery query(walk);
            at.leave_squares(query.square);
            detail::gemma4_meet();
            at.whole_squares(query.square);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                digits.cut(query, r, detail::gemma4_prompt_up<D>(query.square[r]));
            }
        }
        feed.run([&](int tile) {
            if (tile >= tiles) { return; }
            unsigned s[2][2];
            detail::gemma4_prompt_score<Walk>(digits, at.keys(tile) + stage.part * 16 * D, s);
            at.scores(tile, walk.warp)[32 * stage.part] =
                make_uint4(s[0][0], s[1][0], s[0][1], s[1][1]);
        });
        return;
    }
    detail::gemma4_meet();
    if (stage.kind == Stage::Weigh) {
        float square[2];
        at.whole_squares(square);
        const float unit[1] = {args.scale_log2 / detail::gemma4_prompt_up<D>(square[stage.part])};
        detail::Gemma4PromptTotal<1> total;
        total.clear();
        feed.run([&](int tile) {
            const int of = tile - 1;
            if (of < tile0 || of >= tiles) { return; }
            unsigned s[4][1];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const auto take = [&](int half) {
                    return reinterpret_cast<const uint2*>(at.scores(of, half) + 32 * h)[stage.part];
                };
                uint2 pairs = take(0);
                if constexpr (Tile::Halves > 1) {
                    const uint2 its = take(1);
                    pairs           = make_uint2(detail::gemma4_hadd2(pairs.x, its.x),
                                                 detail::gemma4_hadd2(pairs.y, its.y));
                }
                s[2 * h][0]     = pairs.x;
                s[2 * h + 1][0] = pairs.y;
            }
            const detail::Gemma4PromptScales scales = at.scales(of);
            detail::Gemma4PromptWeights<1> w;
            if (walk.clear(of)) {
                w.template score<false>(walk, of, stage.part, s, scales, unit);
            } else {
                w.template score<true>(walk, of, stage.part, s, scales, unit);
            }
            w.grow(total);
            w.code(scales, total);
            store_vec(one_row(weights(of)), make_uint2(w.codes[0][0], w.codes[0][1]));
            store_vec(one_row(weights(of) + 32), make_float2(w.unit[0], w.down[0]));
            if (tile == tiles) {
                store_vec(one_row(totals), make_float2(total.sum[0], total.exponent[0]));
            }
        });
        return;
    }
    detail::Gemma4PromptSums<Tile::Slice> sums;
    detail::Gemma4PromptTotal<2> total;
    sums.clear();
    total.clear();
    float unit[2]   = {total.unit(total.exponent[0]), total.unit(total.exponent[1])};
    const int first = stage.part * Tile::Slice; // of the warp's chunks in its half's
    feed.run([&](int tile) {
        const int of = tile - 2;
        if (of < tile0) { return; }
        const uint4 codes       = load_vec<uint4>(weights(of));
        const float4 to         = load_vec<float4>(weights(of) + 32);
        const unsigned by[2][2] = {{codes.x, codes.y}, {codes.z, codes.w}};
        const float now[2] = {to.x, to.z}, down[2] = {to.y, to.w};
        if (__any_sync(0xffffffffu, now[0] != unit[0] || now[1] != unit[1])) {
            sums.change_unit(unit, now);
            unit[0] = now[0];
            unit[1] = now[1];
        }
        detail::gemma4_prompt_add<Walk>(sums, at.values(of) + first * 16, by, down);
    });
    const float4 all  = load_vec<float4>(totals);
    total.sum[0]      = all.x;
    total.exponent[0] = all.y;
    total.sum[1]      = all.z;
    total.exponent[1] = all.w;
    detail::Gemma4PromptBlocks<D, R, false>{work, part, walk, first}.end(sums, total);
}

} // namespace ninferno::ops
