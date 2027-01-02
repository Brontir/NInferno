#include "core/device.h"
#include "ops/common/mma.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
namespace ninferno::ops::detail::moe {
namespace {
// x as f16 in the staged order: each four values (v0, v1, v2, v3) become the halves (v0, v2, v1,
// v3), the conversion of generic::volta::stage_store, at row stride k. Columns from `live` to k are
// zeros (a zero-padded bank's K reads x of the model's width, so x needs no padded copy first).
__global__ void volta_x_f16_kernel(const __nv_bfloat16* x, int ldx, int rows, int live, int k,
                                   uint2* dst) {
    const std::int64_t per_row = k >> 2;
    const std::int64_t total   = per_row * rows;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t r = i / per_row;
        const std::int64_t g = i - r * per_row;
        if (4 * g >= live) {
            dst[i] = make_uint2(0, 0);
            continue;
        }
        const uint2 v = *reinterpret_cast<const uint2*>(x + r * ldx + 4 * g);
        dst[i]        = make_uint2(bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x5410U)),
                                   bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x7632U)));
    }
}

__device__ __forceinline__ uint2 staged_quartet(unsigned x, unsigned y) {
    return make_uint2(bf16x2_to_f16x2(__byte_perm(x, y, 0x5410U)),
                      bf16x2_to_f16x2(__byte_perm(x, y, 0x7632U)));
}

template <int Width, bool Flat>
__global__ void staged_rows(const __nv_bfloat16* x, int ldx, int rows, int live, int k,
                            uint2* dst) {
    const auto convert = [&](const __nv_bfloat16* source, uint2* target) {
        if constexpr (Width == 4) {
            const auto v = *reinterpret_cast<const uint2*>(source);
            *target      = staged_quartet(v.x, v.y);
        } else {
            const auto v                      = *reinterpret_cast<const uint4*>(source);
            const auto first                  = staged_quartet(v.x, v.y);
            const auto second                 = staged_quartet(v.z, v.w);
            *reinterpret_cast<uint4*>(target) = make_uint4(first.x, first.y, second.x, second.y);
        }
    };
    const auto packet = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (Flat) {
        const auto stop   = static_cast<std::int64_t>(rows) * (k / Width);
        const auto stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
        for (auto i = packet; i < stop; i += stride) convert(x + i * Width, dst + i * (Width / 4));
    } else {
        const auto col = packet * Width;
        if (col >= k) return;
        for (std::int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            auto* target = dst + (r * k + col) / 4;
            if (col < live)
                convert(x + r * ldx + col, target);
            else if constexpr (Width == 4)
                *target = make_uint2(0, 0);
            else
                *reinterpret_cast<uint4*>(target) = make_uint4(0, 0, 0, 0);
        }
    }
}

template <int Width>
void launch_staged(const __nv_bfloat16* x, int ldx, int rows, int live, int k, uint2* dst,
                   cudaStream_t stream) {
    const int per_row = k / Width;
    if (ldx == k && live == k) {
        const auto n     = static_cast<std::int64_t>(rows) * per_row;
        const int blocks = int(std::min<std::int64_t>((n + 255) / 256, 4096));
        staged_rows<Width, true><<<blocks, 256, 0, stream>>>(x, ldx, rows, live, k, dst);
    } else {
        const dim3 grid((per_row + 127) / 128, std::min(rows, 65535));
        staged_rows<Width, false><<<grid, 128, 0, stream>>>(x, ldx, rows, live, k, dst);
    }
}

} }
