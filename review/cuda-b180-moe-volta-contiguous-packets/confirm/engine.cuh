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

// When both planes are contiguous, consume two adjacent quartets
// per transaction without forming a row index. Their order is unchanged.
__global__ void volta_x_contiguous(const uint4* x, std::int64_t packets, uint4* dst) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < packets; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 v = x[i];
        dst[i]        = make_uint4(bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x5410U)),
                                   bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x7632U)),
                                   bf16x2_to_f16x2(__byte_perm(v.z, v.w, 0x5410U)),
                                   bf16x2_to_f16x2(__byte_perm(v.z, v.w, 0x7632U)));
    }
}

bool contiguous_pairs(const void* x, int ldx, int live, int k, const void* dst) {
    return ldx == k && live == k && k % 8 == 0 &&
           (reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(dst)) % 16 == 0;
}

} }
