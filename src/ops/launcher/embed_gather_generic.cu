// ninferno::ops::detail - embedding rows of a table in any format the generic projection path
// decodes (ggml blocks, groupwise Q3..Q8, zero-point int4, ...). Reuse the projection decoder for
// each value. Aligned outputs amortize the lookup over adjacent features.
#include "core/device.h" // CUDA_CHECK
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
    const auto launch = [&]<std::size_t Index>() {
        constexpr auto entry = kFormatFacts[Index].codec;
        // TQ1_0 packs five trits across planes of different lengths.
        // Keep its scalar decoder: pairing regressed on short requests.
        if constexpr (entry.has_value() && *entry != WeightCodec::GgmlTq10) {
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

} // namespace

void embed_gather_generic_launch(const Tensor& ids, const Weight& table, Tensor& out,
                                 cudaStream_t stream) {
    if (!generic::supports(table) || table.k != out.ne[0]) {
        throw std::invalid_argument("embedding: table format, layout or width the generic decode "
                                    "cannot read");
    }
    const generic::GemmArgs a = generic::weight_args(table);
    const auto T              = static_cast<std::int32_t>(ids.ne[0]);
    const auto codec          = generic::codec_of(table);
    if (launch_packed(static_cast<const std::int32_t*>(ids.data), a, codec,
                      static_cast<__nv_bfloat16*>(out.data), T, stream,
                      std::make_index_sequence<kFormatFacts.size()>{})) {
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int64_t n      = static_cast<std::int64_t>(table.k) * T;
    // At most 65535 blocks; the kernel strides over the rest.
    constexpr std::int64_t kMaxBlocks = 65535;
    const int blocks = static_cast<int>(std::min<std::int64_t>((n + 255) / 256, kMaxBlocks));
    embed_gather_generic_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), a, codec, static_cast<__nv_bfloat16*>(out.data),
        T);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
