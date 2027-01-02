// The epilogue of the ggml matrix kernel's route (Family::GgmlMmq): its FP32 plane [T][plane_rows]
// to the call's BF16 segments, with the residual add, the gated product or relu^2 of the call.
#include "ops/generic/generic_gemm_internal.h"
#include "ops/common/arch_limits.h"
#include "ops/common/memory.cuh"

#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace ninferno::ops::detail::generic {
namespace {

// GELU's tanh form through the logistic, as the generic route computes it (generic_gelu_tanh): the
// sum 0.5 * (1 + tanh(u)) cancels to 0 for a gate below about -5.
__device__ __forceinline__ float gelu_tanh(float g) {
    constexpr float kTwoSqrt2Pi = 1.59576912160573071176F; // 2 * sqrt(2 / pi)
    return g / (1.0F + expf(-kTwoSqrt2Pi * (g + 0.044715F * g * g * g)));
}

__device__ __forceinline__ float epilogue_value(const GemmArgs& a, Epilogue epilogue, float v,
                                                float up) {
    if (epilogue == Epilogue::SwiGlu) {
        return (a.gelu_gate != 0 ? gelu_tanh(v) : v / (1.0F + __expf(-v))) * up;
    }
    if (a.relu2 != 0) {
        v = fmaxf(v, 0.0F);
        return v * v;
    }
    return v;
}

// V consecutive rows per thread (V = 4: one 16-byte plane load and one 8-byte BF16 store per token,
// where every segment's rows, stride and base keep the four in one aligned word).
template <int V>
__global__ void mmq_epilogue_kernel(GemmArgs a, Epilogue epilogue, const float* __restrict__ plane,
                                    int plane_rows) {
    // A programmatic dependent of the tile kernel or its fixup; it releases nothing early (a
    // following call may quantize into the workspace this call's plane lives in).
    pdl::wait_for_dependencies();
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) * V;
    if (r >= a.rows) return;
    int s = 0;
    while (s + 1 < a.segments && r >= a.segment_end[s]) ++s;
    const int local = r - (s > 0 ? a.segment_end[s - 1] : 0);
    // A grid's y extent stops at 65535: a longer prefill chunk strides its tokens.
    for (int t = blockIdx.y; t < a.tokens; t += gridDim.y) {
        const float* column = plane + static_cast<std::size_t>(t) * plane_rows;
        auto* out =
            static_cast<__nv_bfloat16*>(a.out[s]) + static_cast<std::size_t>(t) * a.ld[s] + local;
        if constexpr (V == 1) {
            float v = epilogue_value(a, epilogue, column[r],
                                     epilogue == Epilogue::SwiGlu ? column[a.rows + r] : 0.0F);
            if (epilogue == Epilogue::AddResidual) v += __bfloat162float(*out);
            *out = __float2bfloat16(v);
        } else {
            const float4 g = *reinterpret_cast<const float4*>(column + r);
            float4 u       = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (epilogue == Epilogue::SwiGlu) {
                u = *reinterpret_cast<const float4*>(column + a.rows + r);
            }
            float v[4] = {epilogue_value(a, epilogue, g.x, u.x),
                          epilogue_value(a, epilogue, g.y, u.y),
                          epilogue_value(a, epilogue, g.z, u.z),
                          epilogue_value(a, epilogue, g.w, u.w)};
            if (epilogue == Epilogue::AddResidual) {
                const uint2 old = *reinterpret_cast<const uint2*>(out);
                const float2 lo =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.x));
                const float2 hi =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.y));
                v[0] += lo.x;
                v[1] += lo.y;
                v[2] += hi.x;
                v[3] += hi.y;
            }
            const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(v[2], v[3]);
            uint2 word;
            word.x                           = *reinterpret_cast<const unsigned*>(&lo);
            word.y                           = *reinterpret_cast<const unsigned*>(&hi);
            *reinterpret_cast<uint2*>(out) = word;
        }
    }
}

// Multi-output stores have no residual or gate. Resolve the number of segments
// once so each output base and stride is read from a fixed kernel argument.
template <int Segments>
__global__ void store_segments_kernel(GemmArgs a, const float* __restrict__ plane, int plane_rows) {
    pdl::wait_for_dependencies();
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (row >= a.rows) return;
    const auto t = static_cast<std::int64_t>(blockIdx.y);
    int begin    = 0;
    auto* out    = static_cast<__nv_bfloat16*>(a.out[0]);
    int ld       = a.ld[0];
#pragma unroll
    for (int s = 1; s < Segments; ++s) {
        if (row >= a.segment_end[s - 1]) {
            begin = a.segment_end[s - 1];
            out   = static_cast<__nv_bfloat16*>(a.out[s]);
            ld    = a.ld[s];
        }
    }
    out += t * ld + (row - begin);
    const auto* src                = plane + t * plane_rows + row;
    const auto v                   = *reinterpret_cast<const float4*>(src);
    const auto lo                  = __floats2bfloat162_rn(v.x, v.y);
    const auto hi                  = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(out) = make_uint2(load_vec<unsigned>(&lo), load_vec<unsigned>(&hi));
}

// Every segment holds whole aligned four-row words: the four-row kernel's condition.
bool four_rows(const GemmArgs& a, int plane_rows) {
    if ((a.rows % 4) != 0 || (plane_rows % 4) != 0) return false;
    for (int s = 0; s < a.segments; ++s) {
        if ((a.segment_end[s] % 4) != 0 || (a.ld[s] % 4) != 0 ||
            (reinterpret_cast<std::uintptr_t>(a.out[s]) % 8) != 0) {
            return false;
        }
    }
    return true;
}

template <int V, Epilogue E>
__global__ void plane_strip(const float* __restrict__ from, __nv_bfloat16* dst, int width,
                            bool kind) {
    pdl::wait_for_dependencies();
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) * V;
    if (row >= width) return;
    const auto at     = static_cast<int64_t>(width) * blockIdx.y + row;
    const auto source = E == Epilogue::SwiGlu ? at + static_cast<int64_t>(width) * blockIdx.y : at;
    auto* out         = dst + at;
    uint4 packed{};
#pragma unroll
    for (int q = 0; q < V / 4; ++q) {
        const float4 g = *reinterpret_cast<const float4*>(from + source + 4 * q);
        float4 up{};
        if constexpr (E == Epilogue::SwiGlu)
            up = *reinterpret_cast<const float4*>(from + source + width + 4 * q);
        float v[4] = {g.x, g.y, g.z, g.w}, u[4] = {up.x, up.y, up.z, up.w};
        if constexpr (E == Epilogue::SwiGlu) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v[j] = (kind ? gelu_tanh(v[j]) : v[j] / (1.f + __expf(-v[j]))) * u[j];
        } else if (kind) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = fmaxf(v[j], 0.f);
                v[j]    = z * z;
            }
        }
        if constexpr (E == Epilogue::AddResidual) {
            auto old      = *reinterpret_cast<uint2*>(out + 4 * q);
            const auto lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.x));
            const auto hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.y));
            v[0] += lo.x;
            v[1] += lo.y;
            v[2] += hi.x;
            v[3] += hi.y;
        }
        auto l = __floats2bfloat162_rn(v[0], v[1]), h = __floats2bfloat162_rn(v[2], v[3]);
        reinterpret_cast<uint2*>(&packed)[q] =
            make_uint2(load_vec<unsigned>(&l), load_vec<unsigned>(&h));
    }
    if constexpr (V == 8)
        *reinterpret_cast<uint4*>(out) = packed;
    else
        *reinterpret_cast<uint2*>(out) = make_uint2(packed.x, packed.y);
}

template <int V, bool Linear>
void emit_strip(Epilogue e, const GemmArgs& a, const float* plane, cudaStream_t stream) {
    const bool single = Linear && e != Epilogue::SwiGlu;
    int width         = single ? a.rows * a.tokens : a.rows;
    const auto kernel = e == Epilogue::SwiGlu        ? plane_strip<V, Epilogue::SwiGlu>
                        : e == Epilogue::AddResidual ? plane_strip<V, Epilogue::AddResidual>
                                                     : plane_strip<V, Epilogue::Store>;
    const dim3 grid((width + V * 128 - 1) / (V * 128), single ? 1 : a.tokens);
    CUDA_CHECK(pdl::launch_dependent({grid, dim3(128), 0, stream}, kernel, plane,
                                     static_cast<__nv_bfloat16*>(a.out[0]), width,
                                     e == Epilogue::SwiGlu ? a.gelu_gate != 0 : a.relu2 != 0));
}

} // namespace

void launch_mmq_epilogue(Epilogue epilogue, const GemmArgs& args, const float* plane,
                         int plane_rows, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const bool four        = four_rows(args, plane_rows) &&
                      (reinterpret_cast<std::uintptr_t>(plane) % 16) == 0;
    const int per_block    = kThreads * (four ? 4 : 1);
    const dim3 grid((args.rows + per_block - 1) / per_block, std::min(args.tokens, kMaxGridYZ));
    // The short-grid scatter is for independent linear projections only.
    // Keep the original kernel for larger, bandwidth-bound stores.
    if (four && epilogue == Epilogue::Store && args.relu2 == 0 &&
        static_cast<std::int64_t>(grid.x) * args.tokens <= 128) {
        const auto launch = [&]<int Segments>() {
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(kThreads), 0, stream},
                                             store_segments_kernel<Segments>, args, plane,
                                             plane_rows));
        };
        switch (args.segments) {
        case 2:
            return launch.template operator()<2>();
        case 3:
            return launch.template operator()<3>();
        case 4:
            return launch.template operator()<4>();
        }
    }
    if (four) {
        CUDA_CHECK(pdl::launch_dependent({grid, dim3(kThreads), 0, stream},
                                         mmq_epilogue_kernel<4>, args, epilogue, plane,
                                         plane_rows));
    } else {
        CUDA_CHECK(pdl::launch_dependent({grid, dim3(kThreads), 0, stream},
                                         mmq_epilogue_kernel<1>, args, epilogue, plane,
                                         plane_rows));
    }
}

} // namespace ninferno::ops::detail::generic
