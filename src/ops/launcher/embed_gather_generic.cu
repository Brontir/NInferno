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
        if constexpr (entry.has_value() &&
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
        if constexpr (entry.has_value() && *entry != WeightCodec::GgmlTq10) {
            if (codec == *entry) {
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
