// The wide tile's prompt calls of an NVFP4 weight where the chip has the four-bit products
// (sm_120a): an activation of 16 or 8 bits is given as two NVFP4 rows (nvfp4_a4_terms.cuh, decision
// 455).
//
// The tile is generic_w4a4.cu's with half the tokens: eight tokens' first rows and then their
// second ones are the sixteen rows of one product, so a thread holds both sums of a token and its
// epilogue adds them. An output is one sum over K in order at either depth of the tile, so a
// token's bytes do not depend on the call's width.
//
// Apart from generic/: no fit of the route ranking has timed it (relative_fit_inputs.txt).

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/generic/generic_wide.h"
#include "ops/fp4_pairs/nvfp4_a4_terms.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::generic {
namespace {

constexpr int kThreads  = 256; // of the quantizer's CTA, one a token
constexpr int kTogether = kFp4PairGroup;

__host__ __device__ constexpr int first_row(int token) {
    return token / kTogether * (2 * kTogether) + token % kTogether;
}

struct Planes {
    std::uint8_t* codes;
    std::uint8_t* scales;
    float* factors; // what takes a token's sums back to its units
};

// The tile reads whole tiles of scales: those past the call's tokens and past K are zeros, and with
// them the products of what the codes' plane holds there.
template <Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(kThreads) void original_kernel(const __nv_bfloat16* __restrict__ x,
                                                            int ldx, int k, int tokens, Planes to) {
    __shared__ float part[kThreads / 32];
    const int token = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int groups = token < tokens ? k / 16 : 0;
    const int row    = first_row(token);
    const auto load  = [&](int group, float2(&v)[8]) {
        const __nv_bfloat16* from = x + static_cast<std::int64_t>(token) * ldx + group * 16;
        const uint4 a = load_vec<uint4>(from), b = load_vec<uint4>(from + 8);
        const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int p = 0; p < 8; ++p) { v[p] = bf16x2_bits_to_float2(words[p]); }
    };
    float most = 0.0F;
    float2 v[8];
#pragma unroll 1
    for (int g = tid; g < groups; g += kThreads) {
        load(g, v);
#pragma unroll
        for (int p = 0; p < 8; ++p) { most = fmaxf(most, fmaxf(fabsf(v[p].x), fabsf(v[p].y))); }
    }
    most = warp_max(most);
    if ((tid & 31) == 0) { part[tid >> 5] = most; }
    __syncthreads();
    most                         = warp_max((tid & 31) < kThreads / 32 ? part[tid & 31] : 0.0F);
    const auto [factor, inverse] = nvfp4_term_factor(most);
    const int written            = div_up(k, kNvfp4ScaleTileValues) * kNvfp4ScaleTileGroups;
#pragma unroll 1
    for (int g = tid; g < written; g += kThreads) {
        Nvfp4QuantizedK16 terms[kNvfp4Terms]{};
        if (g < groups) {
            load(g, v);
#pragma unroll
            for (int p = 0; p < 8; ++p) { v[p] = {v[p].x * factor, v[p].y * factor}; }
            take_terms(v, terms);
        }
#pragma unroll
        for (int term = 0; term < kNvfp4Terms; ++term) {
            const int at = row + term * kTogether;
            if (g < groups) {
                store_vec(to.codes + static_cast<std::int64_t>(at) * (k / 2) + g * 8,
                          make_uint2(terms[term].codes_lo, terms[term].codes_hi));
            }
            to.scales[nvfp4_a4_scale_offset<Layout>(k, at, g)] = terms[term].scale;
        }
    }
    if (tid == 0 && token < tokens) { to.factors[token] = inverse; }
}

template <Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(kThreads) void clear_kernel(const __nv_bfloat16* __restrict__ x,
                                                            int ldx, int k, int tokens, Planes to) {
    __shared__ float part[kThreads / 32];
    const int token = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int groups = token < tokens ? k / 16 : 0;
    const int row    = first_row(token);
    if (token >= tokens) {
        const int written = div_up(k, kNvfp4ScaleTileValues) * kNvfp4ScaleTileGroups;
        for (int g = tid; g < written; g += blockDim.x) {
            to.scales[nvfp4_a4_scale_offset<Layout>(k, row, g)] = 0;
            to.scales[nvfp4_a4_scale_offset<Layout>(k, row + kTogether, g)] = 0;
        }
        return;
    }

    const auto load  = [&](int group, float2(&v)[8]) {
        const __nv_bfloat16* from = x + static_cast<std::int64_t>(token) * ldx + group * 16;
        const uint4 a = load_vec<uint4>(from), b = load_vec<uint4>(from + 8);
        const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int p = 0; p < 8; ++p) { v[p] = bf16x2_bits_to_float2(words[p]); }
    };
    float most = 0.0F;
    float2 v[8];
#pragma unroll 1
    for (int g = tid; g < groups; g += kThreads) {
        load(g, v);
#pragma unroll
        for (int p = 0; p < 8; ++p) { most = fmaxf(most, fmaxf(fabsf(v[p].x), fabsf(v[p].y))); }
    }
    most = warp_max(most);
    if ((tid & 31) == 0) { part[tid >> 5] = most; }
    __syncthreads();
    most                         = warp_max((tid & 31) < kThreads / 32 ? part[tid & 31] : 0.0F);
    const auto [factor, inverse] = nvfp4_term_factor(most);
    const int written            = div_up(k, kNvfp4ScaleTileValues) * kNvfp4ScaleTileGroups;
#pragma unroll 1
    for (int g = tid; g < written; g += kThreads) {
        Nvfp4QuantizedK16 terms[kNvfp4Terms]{};
        if (g < groups) {
            load(g, v);
#pragma unroll
            for (int p = 0; p < 8; ++p) { v[p] = {v[p].x * factor, v[p].y * factor}; }
            take_terms(v, terms);
        }
#pragma unroll
        for (int term = 0; term < kNvfp4Terms; ++term) {
            const int at = row + term * kTogether;
            if (g < groups) {
                store_vec(to.codes + static_cast<std::int64_t>(at) * (k / 2) + g * 8,
                          make_uint2(terms[term].codes_lo, terms[term].codes_hi));
            }
            to.scales[nvfp4_a4_scale_offset<Layout>(k, at, g)] = terms[term].scale;
        }
    }
    if (tid == 0 && token < tokens) { to.factors[token] = inverse; }
}

template <Nvfp4ScaleLayout Layout, bool Split>
__global__ __launch_bounds__(512) void paired_search(const __nv_bfloat16* __restrict__ x, int ldx,
                                                     int k, int tokens, Planes to) {
    const int token = blockIdx.x, tid = threadIdx.x;
    const int row = first_row(token);
    if (token >= tokens) {
        const int written = div_up(k, kNvfp4ScaleTileValues) * kNvfp4ScaleTileGroups;
        for (int g = tid; g < written; g += blockDim.x) {
            to.scales[nvfp4_a4_scale_offset<Layout>(k, row, g)]             = 0;
            to.scales[nvfp4_a4_scale_offset<Layout>(k, row + kTogether, g)] = 0;
        }
        return;
    }
    constexpr int lanes = Split ? 2 : 1;
    const int group     = tid / lanes;
    const bool live     = group < k / 16;
    float2 v[8];
    float most = 0.0F;
    if (live) {
        const auto* from = x + static_cast<std::int64_t>(token) * ldx + group * 16;
        const uint4 a = load_vec<uint4>(from), b = load_vec<uint4>(from + 8);
        const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            v[p] = bf16x2_bits_to_float2(words[p]);
            most = fmaxf(most, fmaxf(fabsf(v[p].x), fabsf(v[p].y)));
        }
    }
    const unsigned peak = __reduce_max_sync(0xffffffffU, __float_as_uint(most));
    __shared__ unsigned part[16];
    const int lane = tid & 31;
    if (lane == 0) part[tid / 32] = peak;
    __syncthreads();
    const unsigned row_max =
        __reduce_max_sync(0xffffffffU, lane < blockDim.x / 32 ? part[lane] : 0U);
    const int written = div_up(k, kNvfp4ScaleTileValues) * kNvfp4ScaleTileGroups;
    if (group >= written) return;
    const auto [factor, inverse] = nvfp4_term_factor(__uint_as_float(row_max));
    Nvfp4QuantizedK16 terms[kNvfp4Terms]{};
    if (live) {
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            v[p].x *= factor;
            v[p].y *= factor;
        }
        if constexpr (!Split) {
            take_terms(v, terms);
        } else {
            const int i      = lane & 1;
            const auto first = take_term(v, scale_part(i));
            terms[0]         = first;
            float best       = i == 0 ? 0.f : CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < kSecondScales; ++j) {
                float2 rest[8];
#pragma unroll
                for (int p = 0; p < 8; ++p) rest[p] = v[p];
                const auto second = take_term(rest, scale_part(j));
                float error       = 0.0F;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    error = fmaf(rest[p].y, rest[p].y, fmaf(rest[p].x, rest[p].x, error));
                }
                if ((i | j) == 0 || error < best) {
                    best     = error;
                    terms[1] = second;
                }
            }
            const float other = __shfl_xor_sync(3U << (lane & 30), best, 1, 2);
            if (i ? !(best < other) : other < best) return;
        }
    } else if (Split && (lane & 1))
        return;
#pragma unroll
    for (int t = 0; t < kNvfp4Terms; ++t) {
        const int at = row + t * kTogether;
        if (live)
            store_vec(to.codes + static_cast<std::int64_t>(at) * (k / 2) + group * 8,
                      make_uint2(terms[t].codes_lo, terms[t].codes_hi));
        to.scales[nvfp4_a4_scale_offset<Layout>(k, at, group)] = terms[t].scale;
    }
    if (group == 0) to.factors[token] = inverse;
}

} }
