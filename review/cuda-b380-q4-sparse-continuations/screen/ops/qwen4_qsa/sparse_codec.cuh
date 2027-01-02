#pragma once

// How the union-sparse attention stages a tile of 32 keys (8 blocks of 4) of one KV head from the
// paged cache into shared memory: K as BF16 rows and V as FP16 rows, both in the swizzled
// [32][256] tile layout. BF16 storage copies (cp.async, issue); FP8-E4M3 row256 and INT8-G64
// storage copy codes and scales raw a tile ahead (issue_raw, cp.async) and decode them from shared
// memory into the tile (convert). Their K rows are in the Hadamard basis; the caller rotates q.

#include "ops/common/fp8_e4m3.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninferno::ops::detail::qsa {

inline constexpr int kCodecHeadDim  = 256;
inline constexpr int kCodecTileKeys = 32;
inline constexpr int kCodecKvHeads  = 2;
inline constexpr int kCodecPage     = 64;

// 128-byte XOR swizzle of a 256-wide 16-bit tile row (32 chunks of 8 values).
__device__ __forceinline__ int tile_offset(int row, int d) {
    return row * kCodecHeadDim + (((d >> 3) ^ (row & 7)) << 3) + (d & 7);
}

// Element offset of (d, page offset o, head, page) in a page-major [X, 64, 2, N] plane.
__device__ __forceinline__ std::int64_t page_offset(int extent, int page, int head, int o, int d) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(extent) *
               (o + static_cast<std::int64_t>(kCodecPage) *
                        (head + kCodecKvHeads * static_cast<std::int64_t>(page)));
}

struct Bf16Codec {
    const std::int32_t* tables;
    int table_stride;
    const __nv_bfloat16* keys;
    const __half* values;
    static constexpr bool kRaw = false; // copied straight into the tile

    struct Shared {
        int unused;
    };

    // Issues the tile's copies (cp.async); the caller commits and waits.
    __device__ __forceinline__ void issue(Shared&, __nv_bfloat16* k_s, __half* v_s,
                                          const int* block_s, const int* page_s, int kvh, int tid,
                                          int threads, int last_rank) const {
        for (int c = tid; c < kCodecTileKeys * (kCodecHeadDim / 8); c += threads) {
            const int key = c >> 5, d = (c & 31) * 8, blk = key >> 2;
            const int off = tile_offset(key, d);
            const int j   = block_s[blk];
            // A row group's last pool may extend past the live rows. Unwritten values, including
            // NaNs left by an earlier owner, must never enter PV even at zero probability.
            if (j < 0 || j * 4 + (key & 3) > last_rank) {
                store_vec(k_s + off, make_int4(0, 0, 0, 0));
                store_vec(v_s + off, make_int4(0, 0, 0, 0));
                continue;
            }
            const int o            = (j * 4 + (key & 3)) & (kCodecPage - 1);
            const std::int64_t src = page_offset(kCodecHeadDim, page_s[blk], kvh, o, d);
            cp_async<16>(k_s + off, keys + src);
            cp_async<16>(v_s + off, values + src);
        }
    }

    __device__ __forceinline__ float score_scale(const Shared&, int) const { return 1.0F; }
};

// FP8-E4M3 row256: a row is 256 codes and one FP16 scale. K codes enter the tile as their exact
// BF16 values and the score takes the row's scale; V rows are decoded to FP16 (code x scale).
struct Fp8Codec {
    const std::int32_t* tables;
    int table_stride;
    const std::uint8_t* keys;
    const std::uint8_t* values;
    const __half* key_scales;
    const __half* value_scales;

    // The codes and scales of a tile, copied raw (cp.async) a tile ahead, decoded into the tile
    // from shared memory: no global latency in the decode.
    static constexpr bool kRaw = true;

    struct Raw {
        uint4 k[kCodecTileKeys * kCodecHeadDim / 16];
        uint4 v[kCodecTileKeys * kCodecHeadDim / 16];
        __half key_scale[kCodecTileKeys];
        __half value_scale[kCodecTileKeys];
    };

    struct Shared {
        float key_scale[kCodecTileKeys];
    };

    __device__ __forceinline__ void issue_raw(Raw& raw, const int* block_s, const int* page_s,
                                              int kvh, int tid, int threads, int last_rank) const {
        for (int c = tid; c < kCodecTileKeys * (kCodecHeadDim / 16); c += threads) {
            const int key = c >> 4, d = (c & 15) * 16, blk = key >> 2;
            const int j = block_s[blk];
            // A block's keys are consecutive rows of one page: two scales a 4-byte copy.
            const bool scales = (c & 15) == 0 && (key & 1) == 0;
            if (j < 0 || j * 4 + (key & 3) > last_rank) {
                raw.k[c] = make_uint4(0, 0, 0, 0);
                raw.v[c] = make_uint4(0, 0, 0, 0);
                if (scales) {
                    *reinterpret_cast<unsigned*>(&raw.key_scale[key])   = 0U;
                    *reinterpret_cast<unsigned*>(&raw.value_scale[key]) = 0U;
                }
                continue;
            }
            const int o = (j * 4 + (key & 3)) & (kCodecPage - 1);
            cp_async<16>(&raw.k[c], keys + page_offset(kCodecHeadDim, page_s[blk], kvh, o, d));
            cp_async<16>(&raw.v[c], values + page_offset(kCodecHeadDim, page_s[blk], kvh, o, d));
            if (scales) {
                // A 4-byte copy takes two scales. If only one row is live,
                // read just that scale and zero its inactive neighbor.
                if (j * 4 + (key & 3) == last_rank) {
                    const auto off           = page_offset(1, page_s[blk], kvh, o, 0);
                    raw.key_scale[key]       = key_scales[off];
                    raw.value_scale[key]     = value_scales[off];
                    raw.key_scale[key + 1]   = __float2half(0.0F);
                    raw.value_scale[key + 1] = __float2half(0.0F);
                    continue;
                }
                cp_async<4>(&raw.key_scale[key],
                            key_scales + page_offset(1, page_s[blk], kvh, o, 0));
                cp_async<4>(&raw.value_scale[key],
                            value_scales + page_offset(1, page_s[blk], kvh, o, 0));
            }
        }
    }

    __device__ __forceinline__ void convert(const Raw& raw, Shared& shared, __nv_bfloat16* k_s,
                                            __half* v_s, int tid, int threads) const {
        for (int c = tid; c < kCodecTileKeys * (kCodecHeadDim / 16); c += threads) {
            const int key = c >> 4, d = (c & 15) * 16;
            const uint4 kc = raw.k[c], vc = raw.v[c];
            if ((c & 15) == 0) shared.key_scale[key] = __half2float(raw.key_scale[key]);
            const __half vs      = raw.value_scale[key];
            const unsigned kw[4] = {kc.x, kc.y, kc.z, kc.w}, vw[4] = {vc.x, vc.y, vc.z, vc.w};
            const __half2 vs2 = __half2(vs, vs);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned kb[4], vb[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const unsigned word     = (p & 1) ? kw[2 * h + p / 2] >> 16 : kw[2 * h + p / 2];
                    const float2 f          = __half22float2(e4m3x2_to_half2(word & 0xffffU));
                    const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
                    kb[p]                   = *reinterpret_cast<const unsigned*>(&bf);
                    const unsigned vword    = (p & 1) ? vw[2 * h + p / 2] >> 16 : vw[2 * h + p / 2];
                    const __half2 vh        = __hmul2(e4m3x2_to_half2(vword & 0xffffU), vs2);
                    vb[p]                   = *reinterpret_cast<const unsigned*>(&vh);
                }
                const int off = tile_offset(key, d + 8 * h);
                store_vec(k_s + off, make_uint4(kb[0], kb[1], kb[2], kb[3]));
                store_vec(v_s + off, make_uint4(vb[0], vb[1], vb[2], vb[3]));
            }
        }
    }

    __device__ __forceinline__ float score_scale(const Shared& shared, int key) const {
        return shared.key_scale[key];
    }
};

// INT8-G64: a row is 256 codes and four FP16 group scales; K and V rows are decoded (code x
// group scale) to BF16 and FP16.
struct Int8Codec {
    const std::int32_t* tables;
    int table_stride;
    const std::int8_t* keys;
    const std::int8_t* values;
    const __half* key_scales;
    const __half* value_scales;

    static constexpr bool kRaw = true; // as Fp8Codec

    struct Raw {
        uint4 k[kCodecTileKeys * kCodecHeadDim / 16];
        uint4 v[kCodecTileKeys * kCodecHeadDim / 16];
        uint2 key_scale[kCodecTileKeys]; // four FP16 group scales a key
        uint2 value_scale[kCodecTileKeys];
    };

    struct Shared {
        int unused;
    };

    __device__ __forceinline__ void issue_raw(Raw& raw, const int* block_s, const int* page_s,
                                              int kvh, int tid, int threads, int last_rank) const {
        for (int c = tid; c < kCodecTileKeys * (kCodecHeadDim / 16); c += threads) {
            const int key = c >> 4, d = (c & 15) * 16, blk = key >> 2;
            const int j = block_s[blk];
            if (j < 0 || j * 4 + (key & 3) > last_rank) {
                raw.k[c] = make_uint4(0, 0, 0, 0);
                raw.v[c] = make_uint4(0, 0, 0, 0);
                if ((c & 15) == 0) raw.key_scale[key] = raw.value_scale[key] = make_uint2(0, 0);
                continue;
            }
            const int o = (j * 4 + (key & 3)) & (kCodecPage - 1);
            cp_async<16>(&raw.k[c], keys + page_offset(kCodecHeadDim, page_s[blk], kvh, o, d));
            cp_async<16>(&raw.v[c], values + page_offset(kCodecHeadDim, page_s[blk], kvh, o, d));
            if ((c & 15) == 0) {
                cp_async<8>(&raw.key_scale[key],
                            key_scales + page_offset(4, page_s[blk], kvh, o, 0));
                cp_async<8>(&raw.value_scale[key],
                            value_scales + page_offset(4, page_s[blk], kvh, o, 0));
            }
        }
    }

    __device__ __forceinline__ void convert(const Raw& raw, Shared&, __nv_bfloat16* k_s,
                                            __half* v_s, int tid, int threads) const {
        for (int c = tid; c < kCodecTileKeys * (kCodecHeadDim / 16); c += threads) {
            const int key = c >> 4, d = (c & 15) * 16;
            const uint4 kc = raw.k[c], vc = raw.v[c];
            const float ks =
                __half2float(reinterpret_cast<const __half*>(&raw.key_scale[key])[d / 64]);
            const float vs =
                __half2float(reinterpret_cast<const __half*>(&raw.value_scale[key])[d / 64]);
            const unsigned kw[4] = {kc.x, kc.y, kc.z, kc.w}, vw[4] = {vc.x, vc.y, vc.z, vc.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned kb[4], vb[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const unsigned word = kw[2 * h + p / 2] >> (16 * (p & 1));
                    const unsigned vwrd = vw[2 * h + p / 2] >> (16 * (p & 1));
                    const float k0 = static_cast<float>(static_cast<std::int8_t>(word & 0xff)) * ks;
                    const float k1 =
                        static_cast<float>(static_cast<std::int8_t>((word >> 8) & 0xff)) * ks;
                    const float v0 = static_cast<float>(static_cast<std::int8_t>(vwrd & 0xff)) * vs;
                    const float v1 =
                        static_cast<float>(static_cast<std::int8_t>((vwrd >> 8) & 0xff)) * vs;
                    const __nv_bfloat162 kb2 = __floats2bfloat162_rn(k0, k1);
                    const __half2 vb2        = __floats2half2_rn(v0, v1);
                    kb[p]                    = *reinterpret_cast<const unsigned*>(&kb2);
                    vb[p]                    = *reinterpret_cast<const unsigned*>(&vb2);
                }
                const int off = tile_offset(key, d + 8 * h);
                store_vec(k_s + off, make_uint4(kb[0], kb[1], kb[2], kb[3]));
                store_vec(v_s + off, make_uint4(vb[0], vb[1], vb[2], vb[3]));
            }
        }
    }

    __device__ __forceinline__ float score_scale(const Shared&, int) const { return 1.0F; }
};

} // namespace ninferno::ops::detail::qsa
