// ninferno::ops::detail - embedding rows of a table in any format the generic projection path
// decodes (ggml blocks, groupwise Q3..Q8, zero-point int4, ...). Reuse the projection decoder for
// each value. Aligned outputs amortize the lookup over adjacent features.

#include "core/weight.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/launcher/embed_gather.h"
#include "ops/common/arch_limits.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninferno::ops::detail {
namespace vstock {

// A lane decodes a complete IQ2 grid entry. All magnitudes fit
// one byte, so they are exact mantissas in a half at 1024.
template <WeightCodec Codec>
__global__ void embed_gather_iq2(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto token       = static_cast<std::int64_t>(blockIdx.y);
    const int row          = ids[token];
    const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (k >> 8);
    const int p            = k & 255;
    const int ib           = p >> 5;
    const int l            = (p & 31) >> 3;
    const std::uint8_t* cb = a.codes + blk * (Codec == WeightCodec::GgmlIq2S ? 72 : 64);
    unsigned index = 0, signs = 0, ls = 0;
    if (Codec == WeightCodec::GgmlIq2Xxs) {
        const auto* aux  = reinterpret_cast<const unsigned*>(cb + 8 * ib);
        index            = (aux[0] >> (8 * l)) & 0xffU;
        const unsigned t = (aux[1] >> (7 * l)) & 127U;
        signs            = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        ls               = aux[1] >> 28;
    } else {
        const unsigned sc = a.high[blk * 8 + ib];
        ls                = (sc >> (4 * (l >> 1))) & 0xfU;
        if (Codec == WeightCodec::GgmlIq2Xs) {
            const unsigned e = reinterpret_cast<const unsigned short*>(cb)[p >> 3];
            const unsigned t = e >> 9;
            index            = e & 511U;
            signs            = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        } else {
            index = cb[p >> 3] | (((static_cast<unsigned>(cb[64 + ib]) >> (2 * l)) & 3U) << 8);
            signs = cb[32 + (p >> 3)];
        }
    }
    const unsigned* grid = Codec == WeightCodec::GgmlIq2Xxs  ? generic::ggml_iq::kIq2xxsGrid
                           : Codec == WeightCodec::GgmlIq2Xs ? generic::ggml_iq::kIq2xsGrid
                                                             : generic::ggml_iq::kIq2sGrid;
    const float d  = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[blk]);
    const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5F, static_cast<float>(ls))), 0.25F);
    const unsigned words[] = {grid[2 * index], grid[2 * index + 1]};

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values values;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned mantissa = __byte_perm(words[q >> 1], 0u, q & 1 ? 0x4342u : 0x4140u);
        const auto magnitude = __hsub2(__halves2half2(__ushort_as_half(0x6400u | (mantissa & 255u)),
                                                      __ushort_as_half(0x6400u | (mantissa >> 16))),
                                       __float2half2_rn(1024.f));
        const unsigned pair  = signs >> (2 * q);
        const unsigned mask  = ((pair & 1u) << 15) | ((pair & 2u) << 30);
        const auto signed_pair = __halves2half2(
            __ushort_as_half(__half_as_ushort(__low2half(magnitude)) ^ (mask & 0xffffu)),
            __ushort_as_half(__half_as_ushort(__high2half(magnitude)) ^ (mask >> 16)));
        const float2 v  = __half22float2(signed_pair);
        values.pairs[q] = __floats2bfloat162_rn(db * v.x, db * v.y);
    }
    *reinterpret_cast<Values*>(out + token * a.k + k) = values;
}

__global__ void embed_gather_generic_kernel(const std::int32_t* ids, generic::GemmArgs a,
                                            generic::WeightCodec codec, __nv_bfloat16* out,
                                            std::int32_t T) {
    const std::int64_t n      = static_cast<std::int64_t>(a.k) * T;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        const auto t = static_cast<std::int32_t>(i / a.k);
        const auto k = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * a.k);
        out[i]       = __float2bfloat16_rn(generic::decode_element(a, codec, ids[t], k));
    }
}

// All threads in a CTA gather from the same table row. Decode adjacent
// values together so that the compiler can share code and scale loads.
template <WeightCodec Codec, int Values>
__global__ void embed_gather_packed_kernel(const std::int32_t* ids, generic::GemmArgs a,
                                           __nv_bfloat16* out) {
    static_assert(Values == 2 || Values == 4);
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * Values;
    if (k >= a.k) return;
    const auto t    = static_cast<std::int64_t>(blockIdx.y);
    const int row   = ids[t];
    auto* dst       = out + t * a.k + k;
    const auto pair = [&](int i) {
        return __floats2bfloat162_rn(generic::decode_element(a, Codec, row, i),
                                     generic::decode_element(a, Codec, row, i + 1));
    };
    if constexpr (Values == 2) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = pair(k);
    } else {
        const auto lo = pair(k);
        const auto hi = pair(k + 2);
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(load_vec<unsigned>(&lo), load_vec<unsigned>(&hi));
    }
}

// Generate dispatch from the same format facts as generic::codec_of.
// A new generic codec uses its existing decode_element without another list.
template <std::size_t... I>
bool launch_packed(const std::int32_t* ids, const generic::GemmArgs& a, WeightCodec codec,
                   __nv_bfloat16* out, int tokens, cudaStream_t stream, std::index_sequence<I...>) {
    const auto address = reinterpret_cast<std::uintptr_t>(out);
    if (tokens > kMaxGridYZ || a.k % 2 != 0 || address % alignof(__nv_bfloat162) != 0) return false;
    constexpr int threads = 128;
    // Keep two values per lane on small grids. Switch to four when at
    // least 512 full CTAs remain, to reuse more metadata at prefill.
    const bool wide = static_cast<std::int64_t>(a.k) * tokens >= 512 * threads * 4 &&
                      a.k % 4 == 0 && address % alignof(uint2) == 0;
    const auto launch = [&]<std::size_t Index>() {
        constexpr auto entry = kFormatFacts[Index].codec;
        // TQ1_0 packs five trits across planes of different lengths.
        // Keep its scalar decoder: pairing regressed on short requests.
        if constexpr (entry.has_value() && (*entry==WeightCodec::GgmlTq10||*entry==WeightCodec::GgmlTq20)&& *entry != WeightCodec::GgmlTq10) {
            if (codec == *entry) {
                if constexpr (*entry == WeightCodec::GgmlIq2Xxs ||
                              *entry == WeightCodec::GgmlIq2Xs || *entry == WeightCodec::GgmlIq2S) {
                    if (wide && a.k % 8 == 0 && address % 16 == 0) {
                        constexpr int size = 64;
                        const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                        embed_gather_iq2<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                        return true;
                    }
                }
                if (wide) {
                    const dim3 grid((a.k / 4 + threads - 1) / threads, tokens);
                    embed_gather_packed_kernel<*entry, 4>
                        <<<grid, threads, 0, stream>>>(ids, a, out);
                } else {
                    const dim3 grid((a.k / 2 + threads - 1) / threads, tokens);
                    embed_gather_packed_kernel<*entry, 2>
                        <<<grid, threads, 0, stream>>>(ids, a, out);
                }
                return true;
            }
        }
        return false;
    };
    return (launch.template operator()<I>() || ...);
}


}
}
// ninferno::ops::detail - embedding rows of a table in any format the generic projection path
// decodes (ggml blocks, groupwise Q3..Q8, zero-point int4, ...). Reuse the projection decoder for
// each value. Aligned outputs amortize the lookup over adjacent features.

#include "core/weight.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/launcher/embed_gather.h"


#include "ops/generic/generic_gemm.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninferno::ops::detail {

// One warp expands an entire ternary superblock. Each successive
// digit occupies a contiguous plane, independent of the other lanes.
template <bool Tq1>
__global__ void embed_gather_ternary(const std::int32_t* ids, generic::GemmArgs a,
                                     __nv_bfloat16* out) {
    constexpr int width = 256;
    const int block     = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (block >= a.k / width) return;
    const auto t     = static_cast<std::int64_t>(blockIdx.y);
    const auto g     = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + block;
    const int lane   = threadIdx.x % 32;
    const auto* src  = a.codes + g * (Tq1 ? 52 : 64);
    auto* dst        = out + t * a.k + block * width;
    const float d    = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[g]);
    const auto write = [&](int i, int digit) {
        dst[i] = __float2bfloat16_rn(__fmul_rn(static_cast<float>(digit - 1), d));
    };
    if constexpr (Tq1) {
        // TQ1 stores 32 and 16 bytes with five base-three digits,
        // followed by four bytes with four digits.
        const auto plane = [&]<int Stride, int Digits>(int start, int offset) {
            if (lane < Stride) {
                unsigned byte = src[offset + lane];
#pragma unroll
                for (int j = 0; j < Digits; j++) {
                    byte *= 3u;
                    write(start + j * Stride + lane, static_cast<int>(byte >> 8));
                    byte &= 255u;
                }
            }
        };
        plane.template operator()<32, 5>(0, 0);
        plane.template operator()<16, 5>(160, 32);
        plane.template operator()<4, 4>(240, 48);
    } else {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const unsigned byte = src[half * 32 + lane];
#pragma unroll
            for (int j = 0; j < 4; j++) write(half * 128 + 32 * j + lane, (byte >> (2 * j)) & 3u);
        }
    }
}

} // namespace ninferno::ops::detail

#include "ops/common/arch_limits.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninferno::ops::detail {
namespace vterngrid {

// A lane decodes a complete IQ2 grid entry. All magnitudes fit
// one byte, so they are exact mantissas in a half at 1024.
template <WeightCodec Codec>
__global__ void embed_gather_iq2(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto token       = static_cast<std::int64_t>(blockIdx.y);
    const int row          = ids[token];
    const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (k >> 8);
    const int p            = k & 255;
    const int ib           = p >> 5;
    const int l            = (p & 31) >> 3;
    const std::uint8_t* cb = a.codes + blk * (Codec == WeightCodec::GgmlIq2S ? 72 : 64);
    unsigned index = 0, signs = 0, ls = 0;
    if (Codec == WeightCodec::GgmlIq2Xxs) {
        const auto* aux  = reinterpret_cast<const unsigned*>(cb + 8 * ib);
        index            = (aux[0] >> (8 * l)) & 0xffU;
        const unsigned t = (aux[1] >> (7 * l)) & 127U;
        signs            = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        ls               = aux[1] >> 28;
    } else {
        const unsigned sc = a.high[blk * 8 + ib];
        ls                = (sc >> (4 * (l >> 1))) & 0xfU;
        if (Codec == WeightCodec::GgmlIq2Xs) {
            const unsigned e = reinterpret_cast<const unsigned short*>(cb)[p >> 3];
            const unsigned t = e >> 9;
            index            = e & 511U;
            signs            = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        } else {
            index = cb[p >> 3] | (((static_cast<unsigned>(cb[64 + ib]) >> (2 * l)) & 3U) << 8);
            signs = cb[32 + (p >> 3)];
        }
    }
    const unsigned* grid = Codec == WeightCodec::GgmlIq2Xxs  ? generic::ggml_iq::kIq2xxsGrid
                           : Codec == WeightCodec::GgmlIq2Xs ? generic::ggml_iq::kIq2xsGrid
                                                             : generic::ggml_iq::kIq2sGrid;
    const float d  = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[blk]);
    const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5F, static_cast<float>(ls))), 0.25F);
    const unsigned words[] = {grid[2 * index], grid[2 * index + 1]};

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values values;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned mantissa = __byte_perm(words[q >> 1], 0u, q & 1 ? 0x4342u : 0x4140u);
        const auto magnitude = __hsub2(__halves2half2(__ushort_as_half(0x6400u | (mantissa & 255u)),
                                                      __ushort_as_half(0x6400u | (mantissa >> 16))),
                                       __float2half2_rn(1024.f));
        const unsigned pair  = signs >> (2 * q);
        const unsigned mask  = ((pair & 1u) << 15) | ((pair & 2u) << 30);
        const auto signed_pair = __halves2half2(
            __ushort_as_half(__half_as_ushort(__low2half(magnitude)) ^ (mask & 0xffffu)),
            __ushort_as_half(__half_as_ushort(__high2half(magnitude)) ^ (mask >> 16)));
        const float2 v  = __half22float2(signed_pair);
        values.pairs[q] = __floats2bfloat162_rn(db * v.x, db * v.y);
    }
    *reinterpret_cast<Values*>(out + token * a.k + k) = values;
}

__global__ void embed_gather_generic_kernel(const std::int32_t* ids, generic::GemmArgs a,
                                            generic::WeightCodec codec, __nv_bfloat16* out,
                                            std::int32_t T) {
    const std::int64_t n      = static_cast<std::int64_t>(a.k) * T;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        const auto t = static_cast<std::int32_t>(i / a.k);
        const auto k = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * a.k);
        out[i]       = __float2bfloat16_rn(generic::decode_element(a, codec, ids[t], k));
    }
}

// All threads in a CTA gather from the same table row. Decode adjacent
// values together so that the compiler can share code and scale loads.
template <WeightCodec Codec, int Values>
__global__ void embed_gather_packed_kernel(const std::int32_t* ids, generic::GemmArgs a,
                                           __nv_bfloat16* out) {
    static_assert(Values == 2 || Values == 4);
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * Values;
    if (k >= a.k) return;
    const auto t    = static_cast<std::int64_t>(blockIdx.y);
    const int row   = ids[t];
    auto* dst       = out + t * a.k + k;
    const auto pair = [&](int i) {
        return __floats2bfloat162_rn(generic::decode_element(a, Codec, row, i),
                                     generic::decode_element(a, Codec, row, i + 1));
    };
    if constexpr (Values == 2) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = pair(k);
    } else {
        const auto lo = pair(k);
        const auto hi = pair(k + 2);
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(load_vec<unsigned>(&lo), load_vec<unsigned>(&hi));
    }
}

// Generate dispatch from the same format facts as generic::codec_of.
// A new generic codec uses its existing decode_element without another list.
template <std::size_t... I>
bool launch_packed(const std::int32_t* ids, const generic::GemmArgs& a, WeightCodec codec,
                   __nv_bfloat16* out, int tokens, cudaStream_t stream, std::index_sequence<I...>) {
    const auto address = reinterpret_cast<std::uintptr_t>(out);
    if (tokens > kMaxGridYZ || a.k % 2 != 0 || address % alignof(__nv_bfloat162) != 0) return false;
    constexpr int threads = 128;
    // The full tile minimum implies the wide-grid size check below.
    if (a.k % 256 == 0 && address % alignof(uint2) == 0) {
        // Count complete tiles. The existing TQ2 quartet retains higher
        // parallelism on shorter prompts than a warp per block.
        const auto tiles = static_cast<std::int64_t>(a.k / 1024) * tokens;
        const dim3 grid((a.k / 256 + 3) / 4, tokens);
        if (codec == WeightCodec::GgmlTq10 && tiles >= 512) {
            embed_gather_ternary<true><<<grid, threads, 0, stream>>>(ids, a, out);
            return true;
        }
        if (codec == WeightCodec::GgmlTq20 && tiles >= 2048) {
            embed_gather_ternary<false><<<grid, threads, 0, stream>>>(ids, a, out);
            return true;
        }
    }
    // Keep two values per lane on small grids. Switch to four when at
    // least 512 full CTAs remain, to reuse more metadata at prefill.
    const bool wide = static_cast<std::int64_t>(a.k) * tokens >= 512 * threads * 4 &&
                      a.k % 4 == 0 && address % alignof(uint2) == 0;
    const auto launch = [&]<std::size_t Index>() {
        constexpr auto entry = kFormatFacts[Index].codec;
        // TQ1_0 packs five trits across planes of different lengths.
        // Keep its scalar decoder: pairing regressed on short requests.
        if constexpr (entry.has_value() && (*entry==WeightCodec::GgmlTq10||*entry==WeightCodec::GgmlTq20)&& *entry != WeightCodec::GgmlTq10) {
            if (codec == *entry) {
                if constexpr (*entry == WeightCodec::GgmlIq2Xxs ||
                              *entry == WeightCodec::GgmlIq2Xs || *entry == WeightCodec::GgmlIq2S) {
                    if (wide && a.k % 8 == 0 && address % 16 == 0) {
                        constexpr int size = 64;
                        const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                        embed_gather_iq2<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                        return true;
                    }
                }
                if (wide) {
                    const dim3 grid((a.k / 4 + threads - 1) / threads, tokens);
                    embed_gather_packed_kernel<*entry, 4>
                        <<<grid, threads, 0, stream>>>(ids, a, out);
                } else {
                    const dim3 grid((a.k / 2 + threads - 1) / threads, tokens);
                    embed_gather_packed_kernel<*entry, 2>
                        <<<grid, threads, 0, stream>>>(ids, a, out);
                }
                return true;
            }
        }
        return false;
    };
    return (launch.template operator()<I>() || ...);
}


}
}
// ninferno::ops::detail - embedding rows of a table in any format the generic projection path
// decodes (ggml blocks, groupwise Q3..Q8, zero-point int4, ...). Reuse the projection decoder for
// each value. Aligned outputs amortize the lookup over adjacent features.

#include "core/weight.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/launcher/embed_gather.h"
#include "ops/common/arch_limits.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninferno::ops::detail::voldmerge::gg32 {
// Four adjacent GGML bytes encode two groups of four
// separated by sixteen features. Both groups use the same
// metadata. Preserve the explicitly rounded affine operation.
template <WeightCodec Codec>
__global__ void embed_gather_gg32(const std::int32_t* ids, generic::GemmArgs a,
                                  __nv_bfloat16* out) {
    constexpr bool affine = Codec == WeightCodec::GgmlQ41 || Codec == WeightCodec::GgmlQ51;
    constexpr bool five   = Codec == WeightCodec::GgmlQ50 || Codec == WeightCodec::GgmlQ51;
    const int group       = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    if (group >= a.k / 32) return;
    const int offset    = (threadIdx.x & 3) * 4;
    const auto t        = static_cast<std::int64_t>(blockIdx.y);
    const auto ix       = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + group;
    const auto* scales  = reinterpret_cast<const unsigned short*>(a.scales) + ix * (affine ? 2 : 1);
    const float mul     = generic::half_bits(scales[0]);
    const unsigned word = *reinterpret_cast<const unsigned*>(a.codes + 16 * ix + offset);
    const unsigned high = five ? reinterpret_cast<const unsigned*>(a.high)[ix] >> offset : 0;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        auto value = [&](int j) {
            const int q = ((word >> (8 * j + 4 * p)) & 15u) | (((high >> (16 * p + j)) & 1u) << 4);
            if constexpr (affine)
                return __fadd_rn(__fmul_rn(float(q), mul), generic::half_bits(scales[1]));
            else
                return __fmul_rn(float(q - (five ? 16 : 8)), mul);
        };

        struct alignas(8) Four {
            __nv_bfloat162 a, b;
        };

        *reinterpret_cast<Four*>(out + t * a.k + 32 * group + offset + 16 * p) = Four{
            __floats2bfloat162_rn(value(0), value(1)), __floats2bfloat162_rn(value(2), value(3))};
    }
}

} // namespace ninferno::ops::detail::voldmerge::gg32

namespace ninferno::ops::detail::voldmerge {
// Two four-value grid indices share an eight-value sign mask.
// Decode both under the same local scale. Negating the magnitude
// after the FP32 product also preserves the sign of a zero scale.
template <WeightCodec Codec>
__global__ void embed_gather_iq3(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr bool xxs = Codec == WeightCodec::GgmlIq3Xxs;
    const int k        = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto t  = static_cast<std::int64_t>(blockIdx.y);
    const auto ix = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + k / 256;
    const int oct = (k % 256) / 8;
    const float d = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[ix]);
    const auto* c = a.codes + ix * (xxs ? 64 : 104);
    unsigned signs, words[2];
    float mul;
    if constexpr (xxs) {
        const auto aux      = reinterpret_cast<const unsigned*>(a.high)[ix * 8 + oct / 4];
        const unsigned mask = (aux >> (7 * (oct % 4))) & 127u;
        signs               = mask | ((__popc(mask) & 1u) << 7);
        mul                 = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, float(aux >> 28))), 0.5f);
        words[0]            = generic::ggml_iq::kIq3xxsGrid[c[oct * 2]];
        words[1]            = generic::ggml_iq::kIq3xxsGrid[c[oct * 2 + 1]];
    } else {
        const int frac      = (a.high[ix * 4 + oct / 8] >> (4 * ((oct / 4) % 2))) & 15;
        mul                 = __fmul_rn(d, float(2 * frac + 1));
        const unsigned bits = c[64 + oct / 4] >> (2 * (oct % 4));
        words[0]            = generic::ggml_iq::kIq3sGrid[c[oct * 2] | ((bits & 1) << 8)];
        words[1]            = generic::ggml_iq::kIq3sGrid[c[oct * 2 + 1] | ((bits & 2) << 7)];
        signs               = c[72 + oct];
    }
    auto value = [&](int i) {
        const unsigned mag = (words[i / 4] >> (8 * (i % 4))) & 255u;
        const float v      = __fmul_rn(mul, float(mag));
        return ((signs >> i) & 1u) ? -v : v;
    };

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values v;
#pragma unroll
    for (int i = 0; i < 4; i++) v.pairs[i] = __floats2bfloat162_rn(value(2 * i), value(2 * i + 1));
    *reinterpret_cast<Values*>(out + t * a.k + k) = v;
}

namespace {

// Each aligned packet lies within one scale group.
template <WeightCodec Codec>
__global__ void embed_gather_fp4_packets(const int* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr int width = 8;
    const int k         = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (k >= a.k) return;
    const auto t     = static_cast<std::int64_t>(blockIdx.y);
    const int row    = ids[t];
    const auto index = static_cast<std::int64_t>(row) * a.k + k;

    struct alignas(2 * width) Packet {
        __nv_bfloat162 pairs[width / 2];
    };

    Packet value;
    const unsigned word = reinterpret_cast<const unsigned*>(a.codes)[index / 8];
    float scale, gain = 1.f;
    if constexpr (Codec == WeightCodec::Nvfp4) {
        scale = generic::e4m3_value(a.scales[generic::nvfp4_scale_offset(a, row, k / 16)]);
        gain  = generic::Nvfp4Decoder::row_scale(a, row);
    } else {
        scale = generic::e8m0_value(a.scales[index / 32]);
    }
    // Produce doubled E2M1 values using integer byte permutations.
    // Halving a member of this finite alphabet is exact in FP32.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned x, y;
        generic::e2m1x2_bf16(word >> (16 * j), x, y);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const auto v = p ? y : x;
            if constexpr (Codec == WeightCodec::Mxfp4) {
                // One half of an E8M0 power of two fits in BF16.
                const auto raw         = __halves2bfloat162(__ushort_as_bfloat16(v & 65535u),
                                                            __ushort_as_bfloat16(v >> 16));
                value.pairs[2 * j + p] = __hmul2(raw, __float2bfloat162_rn(.5f * scale));
                continue;
            }
            const auto a0 = __bfloat162float(__ushort_as_bfloat16(v & 65535u));
            const auto a1 = __bfloat162float(__ushort_as_bfloat16(v >> 16));
            value.pairs[2 * j + p] =
                __floats2bfloat162_rn((.5f * a0) * scale * gain, (.5f * a1) * scale * gain);
        }
    }
    *reinterpret_cast<Packet*>(out + t * a.k + k) = value;
}

// A lane decodes a complete IQ2 grid entry. All magnitudes fit
// one byte, so they are exact mantissas in a half at 1024.
template <WeightCodec Codec>
__global__ void embed_gather_iq2(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto token       = static_cast<std::int64_t>(blockIdx.y);
    const int row          = ids[token];
    const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (k >> 8);
    const int p            = k & 255;
    const int ib           = p >> 5;
    const int l            = (p & 31) >> 3;
    const std::uint8_t* cb = a.codes + blk * (Codec == WeightCodec::GgmlIq2S ? 72 : 64);
    unsigned index = 0, signs = 0, ls = 0;
    if (Codec == WeightCodec::GgmlIq2Xxs) {
        const auto* aux  = reinterpret_cast<const unsigned*>(cb + 8 * ib);
        index            = (aux[0] >> (8 * l)) & 0xffU;
        const unsigned t = (aux[1] >> (7 * l)) & 127U;
        signs            = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        ls               = aux[1] >> 28;
    } else {
        const unsigned sc = a.high[blk * 8 + ib];
        ls                = (sc >> (4 * (l >> 1))) & 0xfU;
        if (Codec == WeightCodec::GgmlIq2Xs) {
            const unsigned e = reinterpret_cast<const unsigned short*>(cb)[p >> 3];
            const unsigned t = e >> 9;
            index            = e & 511U;
            signs            = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        } else {
            index = cb[p >> 3] | (((static_cast<unsigned>(cb[64 + ib]) >> (2 * l)) & 3U) << 8);
            signs = cb[32 + (p >> 3)];
        }
    }
    const unsigned* grid = Codec == WeightCodec::GgmlIq2Xxs  ? generic::ggml_iq::kIq2xxsGrid
                           : Codec == WeightCodec::GgmlIq2Xs ? generic::ggml_iq::kIq2xsGrid
                                                             : generic::ggml_iq::kIq2sGrid;
    const float d  = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[blk]);
    const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5F, static_cast<float>(ls))), 0.25F);
    const unsigned words[] = {grid[2 * index], grid[2 * index + 1]};

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values values;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned mantissa = __byte_perm(words[q >> 1], 0u, q & 1 ? 0x4342u : 0x4140u);
        const auto magnitude = __hsub2(__halves2half2(__ushort_as_half(0x6400u | (mantissa & 255u)),
                                                      __ushort_as_half(0x6400u | (mantissa >> 16))),
                                       __float2half2_rn(1024.f));
        const unsigned pair  = signs >> (2 * q);
        const unsigned mask  = ((pair & 1u) << 15) | ((pair & 2u) << 30);
        const auto signed_pair = __halves2half2(
            __ushort_as_half(__half_as_ushort(__low2half(magnitude)) ^ (mask & 0xffffu)),
            __ushort_as_half(__half_as_ushort(__high2half(magnitude)) ^ (mask >> 16)));
        const float2 v  = __half22float2(signed_pair);
        values.pairs[q] = __floats2bfloat162_rn(db * v.x, db * v.y);
    }
    *reinterpret_cast<Values*>(out + token * a.k + k) = values;
}

// One aligned packet stays inside its scale and zero-point group.
template <int Group>
__global__ void embed_gather_u4zp(const int* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr int width = 8;
    const int first     = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (first >= a.k) return;
    const auto t     = static_cast<std::int64_t>(blockIdx.y);
    const auto row   = static_cast<std::int64_t>(ids[t]);
    const auto group = row * a.groups_per_row + first / Group;
    const float scale =
        generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[group]);
    const unsigned zp = a.high[group];

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

#pragma unroll
    for (int q = 0; q < width; q += 8) {
        const int k          = first + q;
        const unsigned codes = reinterpret_cast<const unsigned*>(a.codes)[(row * a.k + k) / 8];
        Values result;
        // Unit spacing at 1024 represents every nibble and zero byte exactly.
        const auto base   = __ushort_as_half(0x6400u | zp);
        const auto offset = __halves2half2(base, base);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const auto v    = codes >> (8 * p);
            const auto pair = __halves2half2(__ushort_as_half(0x6400u | (v & 15u)),
                                             __ushort_as_half(0x6400u | ((v >> 4) & 15u)));
            const auto x    = __half22float2(__hsub2(pair, offset));
            result.pairs[p] = __floats2bfloat162_rn(x.x * scale, x.y * scale);
        }
        *reinterpret_cast<Values*>(out + t * a.k + k) = result;
    }
}

__global__ void embed_gather_generic_kernel(const std::int32_t* ids, generic::GemmArgs a,
                                            generic::WeightCodec codec, __nv_bfloat16* out,
                                            std::int32_t T) {
    const std::int64_t n      = static_cast<std::int64_t>(a.k) * T;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        const auto t = static_cast<std::int32_t>(i / a.k);
        const auto k = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * a.k);
        out[i]       = __float2bfloat16_rn(generic::decode_element(a, codec, ids[t], k));
    }
}

// Eight signed 3-bit codes occupy exactly three bytes. Read the
// packet once, with a compile-time shift per value and one group scale.
template <WeightCodec Codec>
__global__ void embed_gather_q3(const int* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr int width = 8, group = Codec == WeightCodec::Q3G64 ? 64 : 128;
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (first >= a.k) return;
    const auto t      = static_cast<std::int64_t>(blockIdx.y);
    const auto base   = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + first / group;
    const float scale = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[base]);

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

#pragma unroll
    for (int q = 0; q < width; q += 8) {
        const int k = first + q;
        Values result;
        const auto* bytes    = a.codes + base * (group * 3 / 8) + 3 * ((k % group) / 8);
        const unsigned codes = bytes[0] | (unsigned(bytes[1]) << 8) | (unsigned(bytes[2]) << 16);
        auto value           = [&](int i) {
            const unsigned bits = (codes >> (3 * i)) & 7u;
            return static_cast<float>(static_cast<int>(bits ^ 4u) - 4) * scale;
        };
#pragma unroll
        for (int p = 0; p < 4; ++p)
            result.pairs[p] = __floats2bfloat162_rn(value(2 * p), value(2 * p + 1));
        *reinterpret_cast<Values*>(out + t * a.k + k) = result;
    }
}

// All threads in a CTA gather from the same table row. Decode adjacent
// values together so that the compiler can share code and scale loads.
// Four two-bit stripes share the same packed bytes. Decode
// those four fields for every byte in a lane's aligned word.
// Adjacent lanes publish adjacent groups of four per stripe.
template <WeightCodec Codec>
__global__ void embed_gather_kplanes(const std::int32_t* ids, generic::GemmArgs a,
                                     __nv_bfloat16* out) {
    constexpr bool three = Codec == WeightCodec::GgmlQ3K;
    const int block      = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    if (block >= a.k / 256) return;
    const auto t    = static_cast<std::int64_t>(blockIdx.y);
    const auto ix   = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + block;
    const int upper = (threadIdx.x >> 3) & 1, byte = 4 * (threadIdx.x & 7);
    const auto* c      = a.codes + ix * (three ? 96 : 64);
    const auto* packed = a.high + ix * (three ? 12 : 16);
    const auto* sc     = reinterpret_cast<const unsigned short*>(a.scales) + ix * (three ? 1 : 2);
    const float mul    = generic::half_bits(sc[0]);
    const unsigned low =
        *reinterpret_cast<const unsigned*>(c + (three ? 32 : 0) + 32 * upper + byte);
    const unsigned signs = three ? *reinterpret_cast<const unsigned*>(c + byte) : 0;
#pragma unroll
    for (int stripe = 0; stripe < 4; ++stripe) {
        const int g = 8 * upper + 2 * stripe + byte / 16;
        float d, m;
        if constexpr (three) {
            const int lo = (packed[g % 8] >> (4 * upper)) & 15;
            const int hi = (packed[8 + g % 4] >> (2 * (g / 4))) & 3;
            d            = mul * float((lo | (hi << 4)) - 32);
        } else {
            d = mul * float(packed[g] & 15);
            m = generic::half_bits(sc[1]) * float(packed[g] >> 4);
        }
        auto decode = [&](int j) {
            const int q = (low >> (8 * j + stripe * 2)) & 3;
            if constexpr (three) {
                const bool positive = (signs >> (8 * j + 4 * upper + stripe)) & 1;
                return d * float(positive ? q : q - 4);
            } else
                return d * float(q) - m;
        };

        struct alignas(8) Four {
            __nv_bfloat162 first, second;
        };

        const int k = 256 * block + 128 * upper + 32 * stripe + byte;
        *reinterpret_cast<Four*>(out + t * a.k + k) =
            Four{__floats2bfloat162_rn(decode(0), decode(1)),
                 __floats2bfloat162_rn(decode(2), decode(3))};
    }
}

template <WeightCodec Codec, int Values>
__global__ void embed_gather_packed_kernel(const std::int32_t* ids, generic::GemmArgs a,
                                           __nv_bfloat16* out) {
    static_assert(Values == 2 || Values == 4);
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * Values;
    if (k >= a.k) return;
    const auto t    = static_cast<std::int64_t>(blockIdx.y);
    const int row   = ids[t];
    auto* dst       = out + t * a.k + k;
    const auto pair = [&](int i) {
// NINFERNO-SPECIAL(arch:sm89): Native E4M3 widening starts on
// Ada. Avoid scalar software conversion where it is unavailable.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
        if constexpr (Codec == WeightCodec::Fp8RowF32 || Codec == WeightCodec::Fp8B128) {
            const auto* src     = a.codes + static_cast<std::int64_t>(row) * a.k + i;
            const unsigned word = unsigned(src[0]) | (unsigned(src[1]) << 8);
            const float scale   = Codec == WeightCodec::Fp8RowF32
                                      ? generic::Fp8RowF32Decoder::row_scale(a, row)
                                      : generic::Fp8B128Decoder::block_scale(a, row, i);
            const auto x        = __half22float2(e4m3x2_to_half2_bits(word));
            // The bitwise decoder widens a reserved NaN to +/-480.
            const float u = (word & 127u) == 127u ? __uint_as_float(0x7fffffffu) : x.x;
            const float v = ((word >> 8) & 127u) == 127u ? __uint_as_float(0x7fffffffu) : x.y;
            return __floats2bfloat162_rn(u * scale, v * scale);
        }
#endif
        return __floats2bfloat162_rn(generic::decode_element(a, Codec, row, i),
                                     generic::decode_element(a, Codec, row, i + 1));
    };
    if constexpr (Values == 2) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = pair(k);
    } else {
        const auto lo = pair(k);
        const auto hi = pair(k + 2);
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(load_vec<unsigned>(&lo), load_vec<unsigned>(&hi));
    }
}

// Four adjacent nibble pairs share one group scale. Signed codes
// toggle their sign bit to make a biased unsigned integer. A U4
// group already supplies its zero point. All these differences
// are exact in half precision at the unit spacing around 1024.
template <WeightCodec Codec>
__global__ void embed_gather_nibbles(const int* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr bool five       = Codec == WeightCodec::Q5;
    constexpr bool asymmetric = Codec != WeightCodec::Q4 && !five;
    constexpr int group       = Codec == WeightCodec::U4ZpG32 ? 32
                                : Codec == WeightCodec::U4Zp  ? 128
                                                              : 64;
    constexpr unsigned bias   = asymmetric ? 0 : five ? 16 : 8;
    const int k               = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto t        = static_cast<std::int64_t>(blockIdx.y);
    const auto row      = static_cast<std::int64_t>(ids[t]);
    const auto g        = row * a.groups_per_row + k / group;
    const float scale   = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[g]);
    const auto base     = asymmetric ? (row * a.k + k) / 8 : g * 8 + (k % 64) / 8;
    const unsigned word = reinterpret_cast<const unsigned*>(a.codes)[base];
    const unsigned high = five ? a.high[base] : 0u;
    const auto zero     = __float2half2_rn(1024.f + float(asymmetric ? a.high[g] : bias));

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values result;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const unsigned byte = (word >> (8 * p)) & 255u;
        const unsigned x    = ((byte & 15u) | (((high >> (2 * p)) & 1u) << 4)) ^ bias;
        const unsigned y    = ((byte >> 4) | (((high >> (2 * p + 1)) & 1u) << 4)) ^ bias;
        const auto code =
            __halves2half2(__ushort_as_half(0x6400u | x), __ushort_as_half(0x6400u | y));
        const auto v    = __half22float2(__hsub2(code, zero));
        result.pairs[p] = __floats2bfloat162_rn(v.x * scale, v.y * scale);
    }
    *reinterpret_cast<Values*>(out + t * a.k + k) = result;
}

// Generate dispatch from the same format facts as generic::codec_of.
// A new generic codec uses its existing decode_element without another list.
template <WeightCodec Codec>
__global__ void embed_gather_iq4(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out);

template <std::size_t... I>
bool launch_packed(const std::int32_t* ids, const generic::GemmArgs& a, WeightCodec codec,
                   __nv_bfloat16* out, int tokens, cudaStream_t stream, std::index_sequence<I...>) {
    const auto address = reinterpret_cast<std::uintptr_t>(out);
    if (tokens > kMaxGridYZ || a.k % 2 != 0 || address % alignof(__nv_bfloat162) != 0) return false;
    if ((codec == WeightCodec::Nvfp4 || codec == WeightCodec::Mxfp4) && a.k % 8 == 0 &&
        static_cast<std::int64_t>(a.k / 1024) * tokens >= 1024 && address % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
        constexpr int lanes = 128;
        const dim3 grid((a.k / 8 + lanes - 1) / lanes, tokens);
        if (codec == WeightCodec::Nvfp4)
            embed_gather_fp4_packets<WeightCodec::Nvfp4><<<grid, lanes, 0, stream>>>(ids, a, out);
        else
            embed_gather_fp4_packets<WeightCodec::Mxfp4><<<grid, lanes, 0, stream>>>(ids, a, out);
        return true;
    }
    constexpr int threads = 128;
    // Keep two values per lane on small grids. Switch to four when at
    // least 512 full CTAs remain, to reuse more metadata at prefill.
    const bool wide = static_cast<std::int64_t>(a.k) * tokens >= 512 * threads * 4 &&
                      a.k % 4 == 0 && address % alignof(uint2) == 0;
    if (wide && a.k % 256 == 0 && static_cast<std::int64_t>(a.k) * tokens >= 1048576 &&
        reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
        constexpr int size = 64;
        const dim3 grid((a.k / 16 + size - 1) / size, tokens);
        if (codec == WeightCodec::GgmlQ2K) {
            embed_gather_kplanes<WeightCodec::GgmlQ2K><<<grid, size, 0, stream>>>(ids, a, out);
            return true;
        }
        if (codec == WeightCodec::GgmlQ3K) {
            embed_gather_kplanes<WeightCodec::GgmlQ3K><<<grid, size, 0, stream>>>(ids, a, out);
            return true;
        }
    }
    const auto launch = [&]<std::size_t Index>() {
        constexpr auto entry = kFormatFacts[Index].codec;
        if constexpr (entry.has_value() && (*entry==WeightCodec::GgmlTq10||*entry==WeightCodec::GgmlTq20)&&
                      (*entry == WeightCodec::Q4 || *entry == WeightCodec::Q5 ||
                       *entry == WeightCodec::U4ZpG32 || *entry == WeightCodec::U4ZpG64 ||
                       *entry == WeightCodec::U4Zp)) {
            if (codec == *entry && wide && static_cast<std::int64_t>(a.k) * tokens >= 1048576 &&
                a.k % 8 == 0 && address % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
                constexpr int size = 128;
                const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                embed_gather_nibbles<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                return true;
            }
        }
        // TQ1_0 packs five trits across planes of different lengths.
        // Keep its scalar decoder: pairing regressed on short requests.
        if constexpr (entry.has_value() && (*entry==WeightCodec::GgmlTq10||*entry==WeightCodec::GgmlTq20)&&
                      (*entry == WeightCodec::GgmlIq3Xxs || *entry == WeightCodec::GgmlIq3S)) {
            if (codec == *entry && wide && a.k % 8 == 0 && address % 16 == 0) {
                constexpr int size = 128;
                const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                embed_gather_iq3<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                return true;
            }
        }
        if constexpr (entry.has_value() && (*entry==WeightCodec::GgmlTq10||*entry==WeightCodec::GgmlTq20)&& *entry != WeightCodec::GgmlTq10) {
            if constexpr ((*entry == WeightCodec::GgmlQ40 || *entry == WeightCodec::GgmlQ41 ||
                           *entry == WeightCodec::GgmlQ50 || *entry == WeightCodec::GgmlQ51)) {
                // Retain the 512-block minimum of the quartet path at
                // twice the work per lane. Count only complete blocks
                // within a row, before multiplying by token count.
                constexpr int values     = 8;
                constexpr int min_blocks = 512;
                const auto full_blocks =
                    static_cast<std::int64_t>(a.k / (threads * values)) * tokens;
                if (codec == *entry && wide && full_blocks >= min_blocks && a.k % 32 == 0 &&
                    reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
                    const dim3 grid((a.k / values + threads - 1) / threads, tokens);
                    gg32::embed_gather_gg32<*entry><<<grid, threads, 0, stream>>>(ids, a, out);
                    return true;
                }
            }
            if (codec == *entry) {
                if constexpr (*entry == WeightCodec::U4ZpG32 || *entry == WeightCodec::U4ZpG64 ||
                              *entry == WeightCodec::U4Zp) {
                    constexpr int group = *entry == WeightCodec::U4ZpG32   ? 32
                                          : *entry == WeightCodec::U4ZpG64 ? 64
                                                                           : 128;
                    if (static_cast<std::int64_t>(a.k / 1024) * tokens >= 2048 && a.k % 8 == 0 &&
                        address % 16 == 0 && reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
                        constexpr int size = 128;
                        const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                        embed_gather_u4zp<group><<<grid, size, 0, stream>>>(ids, a, out);
                        return true;
                    }
                }
                if constexpr (*entry == WeightCodec::GgmlIq2Xxs ||
                              *entry == WeightCodec::GgmlIq2Xs || *entry == WeightCodec::GgmlIq2S) {
                    if (wide && a.k % 8 == 0 && address % 16 == 0) {
                        constexpr int size = 64;
                        const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                        embed_gather_iq2<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                        return true;
                    }
                }
                if (wide) {
                    if constexpr (*entry == WeightCodec::Q3G64 || *entry == WeightCodec::Q3G128) {
                        constexpr int size = 128, width = 8;
                        if (a.k % width == 0 && address % 16 == 0) {
                            const dim3 grid((a.k / width + size - 1) / size, tokens);
                            embed_gather_q3<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                            return true;
                        }
                    }
                    const dim3 grid((a.k / 4 + threads - 1) / threads, tokens);
                    embed_gather_packed_kernel<*entry, 4>
                        <<<grid, threads, 0, stream>>>(ids, a, out);
                } else {
                    const dim3 grid((a.k / 2 + threads - 1) / threads, tokens);
                    embed_gather_packed_kernel<*entry, 2>
                        <<<grid, threads, 0, stream>>>(ids, a, out);
                }
                return true;
            }
        }
        return false;
    };
    if (wide && a.k % 32 == 0 && reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
        constexpr int size = 64;
        const dim3 grid((a.k / 8 + size - 1) / size, tokens);
        if (codec == WeightCodec::GgmlIq4Nl) {
            embed_gather_iq4<WeightCodec::GgmlIq4Nl><<<grid, size, 0, stream>>>(ids, a, out);
            return true;
        }
        if (codec == WeightCodec::GgmlIq4Xs) {
            embed_gather_iq4<WeightCodec::GgmlIq4Xs><<<grid, size, 0, stream>>>(ids, a, out);
            return true;
        }
    }
    return (launch.template operator()<I>() || ...);
}

// A word supplies two sets of four nonlinear values. Reuse
// the register lookup from generic GEMM, converting only exact
// integer codebook entries through BF16 before FP32 scaling.
template <WeightCodec Codec>
__global__ void embed_gather_iq4(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr bool xs = Codec == WeightCodec::GgmlIq4Xs;
    const int group   = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    if (group >= a.k / 32) return;
    const int offset = (threadIdx.x & 3) * 4;
    const auto t     = static_cast<std::int64_t>(blockIdx.y);
    const auto ix    = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + group / (xs ? 8 : 1);
    const auto i     = group % 8;
    float d;
    if constexpr (xs) {
        const unsigned word = reinterpret_cast<const unsigned*>(a.scales)[ix];
        const int lo        = (a.high[ix * 4 + i / 2] >> (4 * (i % 2))) & 15;
        const int hi        = (word >> (16 + 2 * i)) & 3;
        d                   = __fmul_rn(generic::half_bits(word), float((lo | (hi << 4)) - 32));
    } else
        d = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[ix]);
    const auto* row     = a.codes + ix * (xs ? 128 : 16) + (xs ? 16 * i : 0);
    const unsigned word = *reinterpret_cast<const unsigned*>(row + offset);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        unsigned x, y;
        generic::iq4nl_words((word >> (4 * p)) & 0x0f0f0f0fu, x, y);
        auto convert = [&](unsigned bits) {
            const auto v = __bfloat1622float2(load_vec<__nv_bfloat162>(&bits));
            return __floats2bfloat162_rn(__fmul_rn(d, v.x), __fmul_rn(d, v.y));
        };

        struct alignas(8) Four {
            __nv_bfloat162 a, b;
        };

        *reinterpret_cast<Four*>(out + t * a.k + 32 * group + offset + 16 * p) =
            Four{convert(x), convert(y)};
    }
}


}
}
// ninferno::ops::detail - embedding rows of a table in any format the generic projection path
// decodes (ggml blocks, groupwise Q3..Q8, zero-point int4, ...). Reuse the projection decoder for
// each value. Aligned outputs amortize the lookup over adjacent features.

#include "core/weight.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/launcher/embed_gather.h"

#include "ops/common/arch_limits.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninferno::ops::detail::vnewmerge::gg32 {
// Four adjacent GGML bytes encode two groups of four
// separated by sixteen features. Both groups use the same
// metadata. Preserve the explicitly rounded affine operation.
template <WeightCodec Codec>
__global__ void embed_gather_gg32(const std::int32_t* ids, generic::GemmArgs a,
                                  __nv_bfloat16* out) {
    constexpr bool affine = Codec == WeightCodec::GgmlQ41 || Codec == WeightCodec::GgmlQ51;
    constexpr bool five   = Codec == WeightCodec::GgmlQ50 || Codec == WeightCodec::GgmlQ51;
    const int group       = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    if (group >= a.k / 32) return;
    const int offset    = (threadIdx.x & 3) * 4;
    const auto t        = static_cast<std::int64_t>(blockIdx.y);
    const auto ix       = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + group;
    const auto* scales  = reinterpret_cast<const unsigned short*>(a.scales) + ix * (affine ? 2 : 1);
    const float mul     = generic::half_bits(scales[0]);
    const unsigned word = *reinterpret_cast<const unsigned*>(a.codes + 16 * ix + offset);
    const unsigned high = five ? reinterpret_cast<const unsigned*>(a.high)[ix] >> offset : 0;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        auto value = [&](int j) {
            const int q = ((word >> (8 * j + 4 * p)) & 15u) | (((high >> (16 * p + j)) & 1u) << 4);
            if constexpr (affine)
                return __fadd_rn(__fmul_rn(float(q), mul), generic::half_bits(scales[1]));
            else
                return __fmul_rn(float(q - (five ? 16 : 8)), mul);
        };

        struct alignas(8) Four {
            __nv_bfloat162 a, b;
        };

        *reinterpret_cast<Four*>(out + t * a.k + 32 * group + offset + 16 * p) = Four{
            __floats2bfloat162_rn(value(0), value(1)), __floats2bfloat162_rn(value(2), value(3))};
    }
}

} // namespace ninferno::ops::detail::vnewmerge::gg32

namespace ninferno::ops::detail::vnewmerge {
// Two four-value grid indices share an eight-value sign mask.
// Decode both under the same local scale. Negating the magnitude
// after the FP32 product also preserves the sign of a zero scale.
template <WeightCodec Codec>
__global__ void embed_gather_iq3(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr bool xxs = Codec == WeightCodec::GgmlIq3Xxs;
    const int k        = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto t  = static_cast<std::int64_t>(blockIdx.y);
    const auto ix = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + k / 256;
    const int oct = (k % 256) / 8;
    const float d = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[ix]);
    const auto* c = a.codes + ix * (xxs ? 64 : 104);
    unsigned signs, words[2];
    float mul;
    if constexpr (xxs) {
        const auto aux      = reinterpret_cast<const unsigned*>(a.high)[ix * 8 + oct / 4];
        const unsigned mask = (aux >> (7 * (oct % 4))) & 127u;
        signs               = mask | ((__popc(mask) & 1u) << 7);
        mul                 = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, float(aux >> 28))), 0.5f);
        words[0]            = generic::ggml_iq::kIq3xxsGrid[c[oct * 2]];
        words[1]            = generic::ggml_iq::kIq3xxsGrid[c[oct * 2 + 1]];
    } else {
        const int frac      = (a.high[ix * 4 + oct / 8] >> (4 * ((oct / 4) % 2))) & 15;
        mul                 = __fmul_rn(d, float(2 * frac + 1));
        const unsigned bits = c[64 + oct / 4] >> (2 * (oct % 4));
        words[0]            = generic::ggml_iq::kIq3sGrid[c[oct * 2] | ((bits & 1) << 8)];
        words[1]            = generic::ggml_iq::kIq3sGrid[c[oct * 2 + 1] | ((bits & 2) << 7)];
        signs               = c[72 + oct];
    }
    auto value = [&](int i) {
        const unsigned mag = (words[i / 4] >> (8 * (i % 4))) & 255u;
        const float v      = __fmul_rn(mul, float(mag));
        return ((signs >> i) & 1u) ? -v : v;
    };

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values v;
#pragma unroll
    for (int i = 0; i < 4; i++) v.pairs[i] = __floats2bfloat162_rn(value(2 * i), value(2 * i + 1));
    *reinterpret_cast<Values*>(out + t * a.k + k) = v;
}

namespace {

// Each aligned packet lies within one scale group.
template <WeightCodec Codec>
__global__ void embed_gather_fp4_packets(const int* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr int width = 8;
    const int k         = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (k >= a.k) return;
    const auto t     = static_cast<std::int64_t>(blockIdx.y);
    const int row    = ids[t];
    const auto index = static_cast<std::int64_t>(row) * a.k + k;

    struct alignas(2 * width) Packet {
        __nv_bfloat162 pairs[width / 2];
    };

    Packet value;
    const unsigned word = reinterpret_cast<const unsigned*>(a.codes)[index / 8];
    float scale, gain = 1.f;
    if constexpr (Codec == WeightCodec::Nvfp4) {
        scale = generic::e4m3_value(a.scales[generic::nvfp4_scale_offset(a, row, k / 16)]);
        gain  = generic::Nvfp4Decoder::row_scale(a, row);
    } else {
        scale = generic::e8m0_value(a.scales[index / 32]);
    }
    // Produce doubled E2M1 values using integer byte permutations.
    // Halving a member of this finite alphabet is exact in FP32.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned x, y;
        generic::e2m1x2_bf16(word >> (16 * j), x, y);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const auto v = p ? y : x;
            if constexpr (Codec == WeightCodec::Mxfp4) {
                // One half of an E8M0 power of two fits in BF16.
                const auto raw         = __halves2bfloat162(__ushort_as_bfloat16(v & 65535u),
                                                            __ushort_as_bfloat16(v >> 16));
                value.pairs[2 * j + p] = __hmul2(raw, __float2bfloat162_rn(.5f * scale));
                continue;
            }
            const auto a0 = __bfloat162float(__ushort_as_bfloat16(v & 65535u));
            const auto a1 = __bfloat162float(__ushort_as_bfloat16(v >> 16));
            value.pairs[2 * j + p] =
                __floats2bfloat162_rn((.5f * a0) * scale * gain, (.5f * a1) * scale * gain);
        }
    }
    *reinterpret_cast<Packet*>(out + t * a.k + k) = value;
}

// A lane decodes a complete IQ2 grid entry. All magnitudes fit
// one byte, so they are exact mantissas in a half at 1024.
template <WeightCodec Codec>
__global__ void embed_gather_iq2(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto token       = static_cast<std::int64_t>(blockIdx.y);
    const int row          = ids[token];
    const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (k >> 8);
    const int p            = k & 255;
    const int ib           = p >> 5;
    const int l            = (p & 31) >> 3;
    const std::uint8_t* cb = a.codes + blk * (Codec == WeightCodec::GgmlIq2S ? 72 : 64);
    unsigned index = 0, signs = 0, ls = 0;
    if (Codec == WeightCodec::GgmlIq2Xxs) {
        const auto* aux  = reinterpret_cast<const unsigned*>(cb + 8 * ib);
        index            = (aux[0] >> (8 * l)) & 0xffU;
        const unsigned t = (aux[1] >> (7 * l)) & 127U;
        signs            = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        ls               = aux[1] >> 28;
    } else {
        const unsigned sc = a.high[blk * 8 + ib];
        ls                = (sc >> (4 * (l >> 1))) & 0xfU;
        if (Codec == WeightCodec::GgmlIq2Xs) {
            const unsigned e = reinterpret_cast<const unsigned short*>(cb)[p >> 3];
            const unsigned t = e >> 9;
            index            = e & 511U;
            signs            = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        } else {
            index = cb[p >> 3] | (((static_cast<unsigned>(cb[64 + ib]) >> (2 * l)) & 3U) << 8);
            signs = cb[32 + (p >> 3)];
        }
    }
    const unsigned* grid = Codec == WeightCodec::GgmlIq2Xxs  ? generic::ggml_iq::kIq2xxsGrid
                           : Codec == WeightCodec::GgmlIq2Xs ? generic::ggml_iq::kIq2xsGrid
                                                             : generic::ggml_iq::kIq2sGrid;
    const float d  = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[blk]);
    const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5F, static_cast<float>(ls))), 0.25F);
    const unsigned words[] = {grid[2 * index], grid[2 * index + 1]};

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values values;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned mantissa = __byte_perm(words[q >> 1], 0u, q & 1 ? 0x4342u : 0x4140u);
        const auto magnitude = __hsub2(__halves2half2(__ushort_as_half(0x6400u | (mantissa & 255u)),
                                                      __ushort_as_half(0x6400u | (mantissa >> 16))),
                                       __float2half2_rn(1024.f));
        const unsigned pair  = signs >> (2 * q);
        const unsigned mask  = ((pair & 1u) << 15) | ((pair & 2u) << 30);
        const auto signed_pair = __halves2half2(
            __ushort_as_half(__half_as_ushort(__low2half(magnitude)) ^ (mask & 0xffffu)),
            __ushort_as_half(__half_as_ushort(__high2half(magnitude)) ^ (mask >> 16)));
        const float2 v  = __half22float2(signed_pair);
        values.pairs[q] = __floats2bfloat162_rn(db * v.x, db * v.y);
    }
    *reinterpret_cast<Values*>(out + token * a.k + k) = values;
}

// One aligned packet stays inside its scale and zero-point group.
template <int Group>
__global__ void embed_gather_u4zp(const int* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr int width = 8;
    const int first     = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (first >= a.k) return;
    const auto t     = static_cast<std::int64_t>(blockIdx.y);
    const auto row   = static_cast<std::int64_t>(ids[t]);
    const auto group = row * a.groups_per_row + first / Group;
    const float scale =
        generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[group]);
    const unsigned zp = a.high[group];

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

#pragma unroll
    for (int q = 0; q < width; q += 8) {
        const int k          = first + q;
        const unsigned codes = reinterpret_cast<const unsigned*>(a.codes)[(row * a.k + k) / 8];
        Values result;
        // Unit spacing at 1024 represents every nibble and zero byte exactly.
        const auto base   = __ushort_as_half(0x6400u | zp);
        const auto offset = __halves2half2(base, base);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const auto v    = codes >> (8 * p);
            const auto pair = __halves2half2(__ushort_as_half(0x6400u | (v & 15u)),
                                             __ushort_as_half(0x6400u | ((v >> 4) & 15u)));
            const auto x    = __half22float2(__hsub2(pair, offset));
            result.pairs[p] = __floats2bfloat162_rn(x.x * scale, x.y * scale);
        }
        *reinterpret_cast<Values*>(out + t * a.k + k) = result;
    }
}

__global__ void embed_gather_generic_kernel(const std::int32_t* ids, generic::GemmArgs a,
                                            generic::WeightCodec codec, __nv_bfloat16* out,
                                            std::int32_t T) {
    const std::int64_t n      = static_cast<std::int64_t>(a.k) * T;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        const auto t = static_cast<std::int32_t>(i / a.k);
        const auto k = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * a.k);
        out[i]       = __float2bfloat16_rn(generic::decode_element(a, codec, ids[t], k));
    }
}

// Eight signed 3-bit codes occupy exactly three bytes. Read the
// packet once, with a compile-time shift per value and one group scale.
template <WeightCodec Codec>
__global__ void embed_gather_q3(const int* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr int width = 8, group = Codec == WeightCodec::Q3G64 ? 64 : 128;
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (first >= a.k) return;
    const auto t      = static_cast<std::int64_t>(blockIdx.y);
    const auto base   = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + first / group;
    const float scale = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[base]);

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

#pragma unroll
    for (int q = 0; q < width; q += 8) {
        const int k = first + q;
        Values result;
        const auto* bytes    = a.codes + base * (group * 3 / 8) + 3 * ((k % group) / 8);
        const unsigned codes = bytes[0] | (unsigned(bytes[1]) << 8) | (unsigned(bytes[2]) << 16);
        auto value           = [&](int i) {
            const unsigned bits = (codes >> (3 * i)) & 7u;
            return static_cast<float>(static_cast<int>(bits ^ 4u) - 4) * scale;
        };
#pragma unroll
        for (int p = 0; p < 4; ++p)
            result.pairs[p] = __floats2bfloat162_rn(value(2 * p), value(2 * p + 1));
        *reinterpret_cast<Values*>(out + t * a.k + k) = result;
    }
}

// All threads in a CTA gather from the same table row. Decode adjacent
// values together so that the compiler can share code and scale loads.
// Four two-bit stripes share the same packed bytes. Decode
// those four fields for every byte in a lane's aligned word.
// Adjacent lanes publish adjacent groups of four per stripe.
template <WeightCodec Codec>
__global__ void embed_gather_kplanes(const std::int32_t* ids, generic::GemmArgs a,
                                     __nv_bfloat16* out) {
    constexpr bool three = Codec == WeightCodec::GgmlQ3K;
    const int block      = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    if (block >= a.k / 256) return;
    const auto t    = static_cast<std::int64_t>(blockIdx.y);
    const auto ix   = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + block;
    const int upper = (threadIdx.x >> 3) & 1, byte = 4 * (threadIdx.x & 7);
    const auto* c      = a.codes + ix * (three ? 96 : 64);
    const auto* packed = a.high + ix * (three ? 12 : 16);
    const auto* sc     = reinterpret_cast<const unsigned short*>(a.scales) + ix * (three ? 1 : 2);
    const float mul    = generic::half_bits(sc[0]);
    const unsigned low =
        *reinterpret_cast<const unsigned*>(c + (three ? 32 : 0) + 32 * upper + byte);
    const unsigned signs = three ? *reinterpret_cast<const unsigned*>(c + byte) : 0;
#pragma unroll
    for (int stripe = 0; stripe < 4; ++stripe) {
        const int g = 8 * upper + 2 * stripe + byte / 16;
        float d, m;
        if constexpr (three) {
            const int lo = (packed[g % 8] >> (4 * upper)) & 15;
            const int hi = (packed[8 + g % 4] >> (2 * (g / 4))) & 3;
            d            = mul * float((lo | (hi << 4)) - 32);
        } else {
            d = mul * float(packed[g] & 15);
            m = generic::half_bits(sc[1]) * float(packed[g] >> 4);
        }
        auto decode = [&](int j) {
            const int q = (low >> (8 * j + stripe * 2)) & 3;
            if constexpr (three) {
                const bool positive = (signs >> (8 * j + 4 * upper + stripe)) & 1;
                return d * float(positive ? q : q - 4);
            } else
                return d * float(q) - m;
        };

        struct alignas(8) Four {
            __nv_bfloat162 first, second;
        };

        const int k = 256 * block + 128 * upper + 32 * stripe + byte;
        *reinterpret_cast<Four*>(out + t * a.k + k) =
            Four{__floats2bfloat162_rn(decode(0), decode(1)),
                 __floats2bfloat162_rn(decode(2), decode(3))};
    }
}

template <WeightCodec Codec, int Values>
__global__ void embed_gather_packed_kernel(const std::int32_t* ids, generic::GemmArgs a,
                                           __nv_bfloat16* out) {
    static_assert(Values == 2 || Values == 4);
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * Values;
    if (k >= a.k) return;
    const auto t    = static_cast<std::int64_t>(blockIdx.y);
    const int row   = ids[t];
    auto* dst       = out + t * a.k + k;
    const auto pair = [&](int i) {
// NINFERNO-SPECIAL(arch:sm89): Native E4M3 widening starts on
// Ada. Avoid scalar software conversion where it is unavailable.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
        if constexpr (Codec == WeightCodec::Fp8RowF32 || Codec == WeightCodec::Fp8B128) {
            const auto* src     = a.codes + static_cast<std::int64_t>(row) * a.k + i;
            const unsigned word = unsigned(src[0]) | (unsigned(src[1]) << 8);
            const float scale   = Codec == WeightCodec::Fp8RowF32
                                      ? generic::Fp8RowF32Decoder::row_scale(a, row)
                                      : generic::Fp8B128Decoder::block_scale(a, row, i);
            const auto x        = __half22float2(e4m3x2_to_half2_bits(word));
            // The bitwise decoder widens a reserved NaN to +/-480.
            const float u = (word & 127u) == 127u ? __uint_as_float(0x7fffffffu) : x.x;
            const float v = ((word >> 8) & 127u) == 127u ? __uint_as_float(0x7fffffffu) : x.y;
            return __floats2bfloat162_rn(u * scale, v * scale);
        }
#endif
        return __floats2bfloat162_rn(generic::decode_element(a, Codec, row, i),
                                     generic::decode_element(a, Codec, row, i + 1));
    };
    if constexpr (Values == 2) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = pair(k);
    } else {
        const auto lo = pair(k);
        const auto hi = pair(k + 2);
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(load_vec<unsigned>(&lo), load_vec<unsigned>(&hi));
    }
}

// Four adjacent nibble pairs share one group scale. Signed codes
// toggle their sign bit to make a biased unsigned integer. A U4
// group already supplies its zero point. All these differences
// are exact in half precision at the unit spacing around 1024.
template <WeightCodec Codec>
__global__ void embed_gather_nibbles(const int* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr bool five       = Codec == WeightCodec::Q5;
    constexpr bool asymmetric = Codec != WeightCodec::Q4 && !five;
    constexpr int group       = Codec == WeightCodec::U4ZpG32 ? 32
                                : Codec == WeightCodec::U4Zp  ? 128
                                                              : 64;
    constexpr unsigned bias   = asymmetric ? 0 : five ? 16 : 8;
    const int k               = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto t        = static_cast<std::int64_t>(blockIdx.y);
    const auto row      = static_cast<std::int64_t>(ids[t]);
    const auto g        = row * a.groups_per_row + k / group;
    const float scale   = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[g]);
    const auto base     = asymmetric ? (row * a.k + k) / 8 : g * 8 + (k % 64) / 8;
    const unsigned word = reinterpret_cast<const unsigned*>(a.codes)[base];
    const unsigned high = five ? a.high[base] : 0u;
    const auto zero     = __float2half2_rn(1024.f + float(asymmetric ? a.high[g] : bias));

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values result;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const unsigned byte = (word >> (8 * p)) & 255u;
        const unsigned x    = ((byte & 15u) | (((high >> (2 * p)) & 1u) << 4)) ^ bias;
        const unsigned y    = ((byte >> 4) | (((high >> (2 * p + 1)) & 1u) << 4)) ^ bias;
        const auto code =
            __halves2half2(__ushort_as_half(0x6400u | x), __ushort_as_half(0x6400u | y));
        const auto v    = __half22float2(__hsub2(code, zero));
        result.pairs[p] = __floats2bfloat162_rn(v.x * scale, v.y * scale);
    }
    *reinterpret_cast<Values*>(out + t * a.k + k) = result;
}

// Generate dispatch from the same format facts as generic::codec_of.
// A new generic codec uses its existing decode_element without another list.
template <WeightCodec Codec>
__global__ void embed_gather_iq4(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out);

template <std::size_t... I>
bool launch_packed(const std::int32_t* ids, const generic::GemmArgs& a, WeightCodec codec,
                   __nv_bfloat16* out, int tokens, cudaStream_t stream, std::index_sequence<I...>) {
    const auto address = reinterpret_cast<std::uintptr_t>(out);
    if (tokens > kMaxGridYZ || a.k % 2 != 0 || address % alignof(__nv_bfloat162) != 0) return false;
    if ((codec == WeightCodec::Nvfp4 || codec == WeightCodec::Mxfp4) && a.k % 8 == 0 &&
        static_cast<std::int64_t>(a.k / 1024) * tokens >= 1024 && address % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
        constexpr int lanes = 128;
        const dim3 grid((a.k / 8 + lanes - 1) / lanes, tokens);
        if (codec == WeightCodec::Nvfp4)
            embed_gather_fp4_packets<WeightCodec::Nvfp4><<<grid, lanes, 0, stream>>>(ids, a, out);
        else
            embed_gather_fp4_packets<WeightCodec::Mxfp4><<<grid, lanes, 0, stream>>>(ids, a, out);
        return true;
    }
    constexpr int threads = 128;
    // The full tile minimum implies the wide-grid size check below.
    if (a.k % 256 == 0 && address % alignof(uint2) == 0) {
        // Count complete tiles. The existing TQ2 quartet retains higher
        // parallelism on shorter prompts than a warp per block.
        const auto tiles = static_cast<std::int64_t>(a.k / 1024) * tokens;
        const dim3 grid((a.k / 256 + 3) / 4, tokens);
        if (codec == WeightCodec::GgmlTq10 && tiles >= 512) {
            embed_gather_ternary<true><<<grid, threads, 0, stream>>>(ids, a, out);
            return true;
        }
        if (codec == WeightCodec::GgmlTq20 && tiles >= 2048) {
            embed_gather_ternary<false><<<grid, threads, 0, stream>>>(ids, a, out);
            return true;
        }
    }
    // Keep two values per lane on small grids. Switch to four when at
    // least 512 full CTAs remain, to reuse more metadata at prefill.
    const bool wide = static_cast<std::int64_t>(a.k) * tokens >= 512 * threads * 4 &&
                      a.k % 4 == 0 && address % alignof(uint2) == 0;
    if (wide && a.k % 256 == 0 && static_cast<std::int64_t>(a.k) * tokens >= 1048576 &&
        reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
        constexpr int size = 64;
        const dim3 grid((a.k / 16 + size - 1) / size, tokens);
        if (codec == WeightCodec::GgmlQ2K) {
            embed_gather_kplanes<WeightCodec::GgmlQ2K><<<grid, size, 0, stream>>>(ids, a, out);
            return true;
        }
        if (codec == WeightCodec::GgmlQ3K) {
            embed_gather_kplanes<WeightCodec::GgmlQ3K><<<grid, size, 0, stream>>>(ids, a, out);
            return true;
        }
    }
    const auto launch = [&]<std::size_t Index>() {
        constexpr auto entry = kFormatFacts[Index].codec;
        if constexpr (entry.has_value() && (*entry==WeightCodec::GgmlTq10||*entry==WeightCodec::GgmlTq20)&&
                      (*entry == WeightCodec::Q4 || *entry == WeightCodec::Q5 ||
                       *entry == WeightCodec::U4ZpG32 || *entry == WeightCodec::U4ZpG64 ||
                       *entry == WeightCodec::U4Zp)) {
            if (codec == *entry && wide && static_cast<std::int64_t>(a.k) * tokens >= 1048576 &&
                a.k % 8 == 0 && address % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
                constexpr int size = 128;
                const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                embed_gather_nibbles<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                return true;
            }
        }
        // TQ1_0 packs five trits across planes of different lengths.
        // Keep its scalar decoder: pairing regressed on short requests.
        if constexpr (entry.has_value() && (*entry==WeightCodec::GgmlTq10||*entry==WeightCodec::GgmlTq20)&&
                      (*entry == WeightCodec::GgmlIq3Xxs || *entry == WeightCodec::GgmlIq3S)) {
            if (codec == *entry && wide && a.k % 8 == 0 && address % 16 == 0) {
                constexpr int size = 128;
                const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                embed_gather_iq3<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                return true;
            }
        }
        if constexpr (entry.has_value() && (*entry==WeightCodec::GgmlTq10||*entry==WeightCodec::GgmlTq20)&& *entry != WeightCodec::GgmlTq10) {
            if constexpr ((*entry == WeightCodec::GgmlQ40 || *entry == WeightCodec::GgmlQ41 ||
                           *entry == WeightCodec::GgmlQ50 || *entry == WeightCodec::GgmlQ51)) {
                // Retain the 512-block minimum of the quartet path at
                // twice the work per lane. Count only complete blocks
                // within a row, before multiplying by token count.
                constexpr int values     = 8;
                constexpr int min_blocks = 512;
                const auto full_blocks =
                    static_cast<std::int64_t>(a.k / (threads * values)) * tokens;
                if (codec == *entry && wide && full_blocks >= min_blocks && a.k % 32 == 0 &&
                    reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
                    const dim3 grid((a.k / values + threads - 1) / threads, tokens);
                    gg32::embed_gather_gg32<*entry><<<grid, threads, 0, stream>>>(ids, a, out);
                    return true;
                }
            }
            if (codec == *entry) {
                if constexpr (*entry == WeightCodec::U4ZpG32 || *entry == WeightCodec::U4ZpG64 ||
                              *entry == WeightCodec::U4Zp) {
                    constexpr int group = *entry == WeightCodec::U4ZpG32   ? 32
                                          : *entry == WeightCodec::U4ZpG64 ? 64
                                                                           : 128;
                    if (static_cast<std::int64_t>(a.k / 1024) * tokens >= 2048 && a.k % 8 == 0 &&
                        address % 16 == 0 && reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
                        constexpr int size = 128;
                        const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                        embed_gather_u4zp<group><<<grid, size, 0, stream>>>(ids, a, out);
                        return true;
                    }
                }
                if constexpr (*entry == WeightCodec::GgmlIq2Xxs ||
                              *entry == WeightCodec::GgmlIq2Xs || *entry == WeightCodec::GgmlIq2S) {
                    if (wide && a.k % 8 == 0 && address % 16 == 0) {
                        constexpr int size = 64;
                        const dim3 grid((a.k / 8 + size - 1) / size, tokens);
                        embed_gather_iq2<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                        return true;
                    }
                }
                if (wide) {
                    if constexpr (*entry == WeightCodec::Q3G64 || *entry == WeightCodec::Q3G128) {
                        constexpr int size = 128, width = 8;
                        if (a.k % width == 0 && address % 16 == 0) {
                            const dim3 grid((a.k / width + size - 1) / size, tokens);
                            embed_gather_q3<*entry><<<grid, size, 0, stream>>>(ids, a, out);
                            return true;
                        }
                    }
                    const dim3 grid((a.k / 4 + threads - 1) / threads, tokens);
                    embed_gather_packed_kernel<*entry, 4>
                        <<<grid, threads, 0, stream>>>(ids, a, out);
                } else {
                    const dim3 grid((a.k / 2 + threads - 1) / threads, tokens);
                    embed_gather_packed_kernel<*entry, 2>
                        <<<grid, threads, 0, stream>>>(ids, a, out);
                }
                return true;
            }
        }
        return false;
    };
    if (wide && a.k % 32 == 0 && reinterpret_cast<std::uintptr_t>(a.codes) % 4 == 0) {
        constexpr int size = 64;
        const dim3 grid((a.k / 8 + size - 1) / size, tokens);
        if (codec == WeightCodec::GgmlIq4Nl) {
            embed_gather_iq4<WeightCodec::GgmlIq4Nl><<<grid, size, 0, stream>>>(ids, a, out);
            return true;
        }
        if (codec == WeightCodec::GgmlIq4Xs) {
            embed_gather_iq4<WeightCodec::GgmlIq4Xs><<<grid, size, 0, stream>>>(ids, a, out);
            return true;
        }
    }
    return (launch.template operator()<I>() || ...);
}

// A word supplies two sets of four nonlinear values. Reuse
// the register lookup from generic GEMM, converting only exact
// integer codebook entries through BF16 before FP32 scaling.
template <WeightCodec Codec>
__global__ void embed_gather_iq4(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    constexpr bool xs = Codec == WeightCodec::GgmlIq4Xs;
    const int group   = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    if (group >= a.k / 32) return;
    const int offset = (threadIdx.x & 3) * 4;
    const auto t     = static_cast<std::int64_t>(blockIdx.y);
    const auto ix    = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + group / (xs ? 8 : 1);
    const auto i     = group % 8;
    float d;
    if constexpr (xs) {
        const unsigned word = reinterpret_cast<const unsigned*>(a.scales)[ix];
        const int lo        = (a.high[ix * 4 + i / 2] >> (4 * (i % 2))) & 15;
        const int hi        = (word >> (16 + 2 * i)) & 3;
        d                   = __fmul_rn(generic::half_bits(word), float((lo | (hi << 4)) - 32));
    } else
        d = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[ix]);
    const auto* row     = a.codes + ix * (xs ? 128 : 16) + (xs ? 16 * i : 0);
    const unsigned word = *reinterpret_cast<const unsigned*>(row + offset);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        unsigned x, y;
        generic::iq4nl_words((word >> (4 * p)) & 0x0f0f0f0fu, x, y);
        auto convert = [&](unsigned bits) {
            const auto v = __bfloat1622float2(load_vec<__nv_bfloat162>(&bits));
            return __floats2bfloat162_rn(__fmul_rn(d, v.x), __fmul_rn(d, v.y));
        };

        struct alignas(8) Four {
            __nv_bfloat162 a, b;
        };

        *reinterpret_cast<Four*>(out + t * a.k + 32 * group + offset + 16 * p) =
            Four{convert(x), convert(y)};
    }
}


}
}
