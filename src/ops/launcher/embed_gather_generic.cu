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

namespace ninferno::ops::detail::gg32 {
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

} // namespace ninferno::ops::detail::gg32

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
        if constexpr (entry.has_value() && *entry != WeightCodec::GgmlTq10) {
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
