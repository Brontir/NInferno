#include "ninferno/ops/gemma4_vision.h"
#include "core/device_class.h"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninferno::ops {
namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::invalid_argument(what); }
}

void check_launch(const char* op) {
    if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": launch failed: " + cudaGetErrorString(status));
    }
}

bool contiguous_bf16(const Tensor& t) {
    return t.dtype == DType::BF16 && t.data != nullptr && t.is_contiguous();
}

// A narrow row needs fewer lanes. Group adjacent patches in the same CTA.
template <class Value, bool Stripe>
constexpr int kPatchesPerBlock = std::is_same_v<Value, Bf16PairPack<1>> && !Stripe ? 4 : 1;

// The two spatial grid axes give the table coordinates directly. The first
// block in each raster row writes IDs reused by every attention layer.
template <class Value, bool Stripe>
__global__ void vision_add_position_kernel(const Value* __restrict__ table, int side, int width,
                                           int rows, int features,
                                           std::int32_t* __restrict__ positions,
                                           Value* __restrict__ x) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0 && blockIdx.y == 0 &&
        (kPatchesPerBlock<Value, Stripe> == 1 || threadIdx.y == 0)) {
        for (std::int64_t py = blockIdx.z; py < rows; py += gridDim.z) {
            for (std::int64_t px = threadIdx.x; px < width; px += blockDim.x) {
                const auto patch         = py * width + px;
                positions[2 * patch]     = static_cast<std::int32_t>(px);
                positions[2 * patch + 1] = static_cast<std::int32_t>(py);
            }
        }
    }
    if (d >= features) { return; }
    if constexpr (!std::is_same_v<Value, __nv_bfloat16>) {
        auto px = static_cast<std::int64_t>(blockIdx.y);
        if constexpr (kPatchesPerBlock<Value, Stripe> > 1) {
            px = px * kPatchesPerBlock<Value, Stripe> + threadIdx.y;
            if (px >= width) { return; }
        }
        const auto py = static_cast<std::int64_t>(blockIdx.z);
        for (int row = d; row < features; row += blockDim.x) {
            const auto index = (py * width + px) * features + row;
            const auto a     = table[px * features + row];
            const auto b     = table[(side + py) * features + row];
            const auto v     = x[index];
            Value r;
#pragma unroll
            for (int j = 0; j < int(sizeof(Value) / sizeof(__nv_bfloat162)); ++j) {
                const float lo = __low2float(a.pair[j]) + __low2float(b.pair[j]);
                const float hi = __high2float(a.pair[j]) + __high2float(b.pair[j]);
                r.pair[j]      = __floats2bfloat162_rn(__low2float(v.pair[j]) + lo,
                                                       __high2float(v.pair[j]) + hi);
            }
            x[index] = r;
            if constexpr (!Stripe) { break; }
        }
    } else {
        for (std::int64_t py = blockIdx.z; py < rows; py += gridDim.z) {
            for (std::int64_t px = blockIdx.y; px < width; px += gridDim.y) {
                const auto index = (py * width + px) * features + d;
                const float pos  = __bfloat162float(table[px * features + d]) +
                                  __bfloat162float(table[(side + py) * features + d]);
                x[index] = __float2bfloat16_rn(__bfloat162float(x[index]) + pos);
            }
        }
    }
}

// One raster CTA keeps the exact BF16 residual through the same
// 256-lane pair reduction as ordinary RMSNorm. Stage all axis rows
// before issuing the in-place writes, including the partial stripe.
template <int Passes>
__global__ void vision_position_norm_kernel(const __nv_bfloat162* __restrict__ table, int side,
                                            int d, std::int32_t* __restrict__ positions,
                                            __nv_bfloat162* __restrict__ x,
                                            const __nv_bfloat162* __restrict__ weight, float eps,
                                            __nv_bfloat162* __restrict__ out) {
    constexpr int block = 256;
    const auto patch    = std::int64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const auto columns  = d / 2;
    const auto off      = patch * columns;
    const auto a        = std::int64_t(blockIdx.x) * columns;
    const auto b        = (std::int64_t(side) + blockIdx.y) * columns;
    __nv_bfloat162 values[Passes], gains[Passes];
    __nv_bfloat162 patch_values[Passes], ax[Passes], ay[Passes];
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + block * j;
        if (j + 1 < Passes || i < columns) {
            patch_values[j] = x[off + i];
            ax[j]           = table[a + i];
            ay[j]           = table[b + i];
            gains[j]        = weight[i];
        }
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + block * j;
        if (j + 1 < Passes || i < columns) {
            const auto v = __bfloat1622float2(patch_values[j]);
            const auto u = __bfloat1622float2(ax[j]);
            const auto w = __bfloat1622float2(ay[j]);
            values[j]    = __floats2bfloat162_rn(v.x + (u.x + w.x), v.y + (u.y + w.y));
            x[off + i]   = values[j];
            const auto y = __bfloat1622float2(values[j]);
            sum += y.x * y.x + y.y * y.y;
        }
    }
    if (threadIdx.x == 0) {
        reinterpret_cast<int2*>(positions)[patch] = make_int2(blockIdx.x, blockIdx.y);
    }
    __shared__ float sums[block / kWarpSize];
    __shared__ float inverse;
    const auto total = block_reduce_sum<block>(sum, sums);
    if (threadIdx.x == 0) inverse = rsqrtf(total / static_cast<float>(d) + eps);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + block * j;
        if (j + 1 < Passes || i < columns) {
            const auto v = __bfloat1622float2(values[j]);
            const auto w = __bfloat1622float2(gains[j]);
            out[off + i] = __floats2bfloat162_rn(v.x * inverse * w.x, v.y * inverse * w.y);
        }
    }
}


constexpr int kQkvWarps = 4;

struct QkvParams {
    const __nv_bfloat16* src[3];
    std::int64_t src_stride[3]; // elements between tokens
    const __nv_bfloat16* weight[2];
    const std::int32_t* positions;
    __nv_bfloat16* out[3];
    int head_dim;
    int heads;
    int tokens;
    float eps;
    float theta;
    float q_scale;
};

// One warp per (token, head, q|k|v) vector; each lane holds pairs (i, i + D/2).
__global__ void __launch_bounds__(kQkvWarps * 32)
    vision_qkv_kernel(const __grid_constant__ QkvParams p) {
    const int warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (warp >= p.tokens * p.heads * 3) { return; }
    const int which = warp % 3;
    const int rest  = warp / 3;
    const int h     = rest % p.heads;
    const int t     = rest / p.heads;
    const int d     = p.head_dim;
    const int half  = d / 2;
    const int quart = d / 4;
    const __nv_bfloat16* x = (which == 0   ? p.src[0]
                              : which == 1 ? p.src[1]
                                           : p.src[2]) +
                             static_cast<std::int64_t>(t) * (which == 0   ? p.src_stride[0]
                                                             : which == 1 ? p.src_stride[1]
                                                                          : p.src_stride[2]) +
                             static_cast<std::int64_t>(h) * d;
    float ss = 0.0F;
    for (int i = lane; i < d; i += 32) {
        const float v = __bfloat162float(x[i]);
        ss += v * v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ss += __shfl_xor_sync(0xffffffffU, ss, o); }
    const float inv = rsqrtf(ss / static_cast<float>(d) + p.eps);
    __nv_bfloat16* y = (which == 0   ? p.out[0]
                        : which == 1 ? p.out[1]
                                     : p.out[2]) +
                       (static_cast<std::int64_t>(t) * p.heads + h) * d;
    if (which == 2) {
        for (int i = lane; i < d; i += 32) { y[i] = __float2bfloat16(__bfloat162float(x[i]) * inv); }
        return;
    }
    const __nv_bfloat16* w = which == 0 ? p.weight[0] : p.weight[1];
    const float scale      = which == 0 ? p.q_scale : 1.0F;
    for (int i = lane; i < half; i += 32) {
        const float a    = __bfloat162float(x[i]) * inv * __bfloat162float(w[i]);
        const float b    = __bfloat162float(x[i + half]) * inv * __bfloat162float(w[i + half]);
        const int axis   = i < quart ? 0 : 1;
        const int j      = i < quart ? i : i - quart;
        const float pos  = static_cast<float>(p.positions[2 * t + axis]);
        const float freq = powf(p.theta, -4.0F * static_cast<float>(j) / static_cast<float>(d));
        float s, c;
        sincosf(pos * freq, &s, &c);
        y[i]        = __float2bfloat16((a * c - b * s) * scale);
        y[i + half] = __float2bfloat16((b * c + a * s) * scale);
    }
}

// Four adjacent heads share one set of Q/K rotations. The norm still
// visits the original per-lane sequence, including the partial last warp.
constexpr int kTileHeads = 4;

template <int D>
__global__ void vision_head_tile(const __grid_constant__ QkvParams p) {
    constexpr int half = D / 2, quart = D / 4;
    const int lane  = threadIdx.x & 31;
    const int t     = blockIdx.x;
    const int h     = blockIdx.y * kTileHeads + threadIdx.x / 96;
    const int which = (threadIdx.x / 32) % 3;
    __shared__ float2 rotation[half];
    if (threadIdx.x < half) {
        const int i      = threadIdx.x;
        const int axis   = i < quart ? 0 : 1;
        const int j      = i < quart ? i : i - quart;
        const float pos  = static_cast<float>(p.positions[2 * t + axis]);
        const float freq = powf(p.theta, -4.f * static_cast<float>(j) / static_cast<float>(D));
        float s, c;
        sincosf(pos * freq, &s, &c);
        rotation[i] = make_float2(s, c);
    }
    const auto* x = p.src[which] + std::int64_t(t) * p.src_stride[which] +
                    std::int64_t(h < p.heads ? h : 0) * D;
    float ss = 0;
    if (h < p.heads) {
#pragma unroll
        for (int i = lane; i < D; i += 32) {
            const float v = __bfloat162float(x[i]);
            ss += v * v;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, o);
    const float inv = rsqrtf(ss / static_cast<float>(D) + p.eps);
    __syncthreads();
    if (h >= p.heads) return;
    auto* y = p.out[which] + (std::int64_t(t) * p.heads + h) * D;
    if (which == 2) {
#pragma unroll
        for (int i = lane; i < D; i += 32) y[i] = __float2bfloat16(__bfloat162float(x[i]) * inv);
        return;
    }
    const auto* w     = p.weight[which];
    const float scale = which == 0 ? p.q_scale : 1.f;
#pragma unroll
    for (int i = lane; i < half; i += 32) {
        const float a  = __bfloat162float(x[i]) * inv * __bfloat162float(w[i]);
        const float b  = __bfloat162float(x[i + half]) * inv * __bfloat162float(w[i + half]);
        const float2 r = rotation[i];
        // Match the generic kernel: round the sine term before
        // the cosine FMA. An unconstrained sum can swap that order.
        y[i]        = __float2bfloat16(__fmaf_rn(a, r.y, -__fmul_rn(b, r.x)) * scale);
        y[i + half] = __float2bfloat16(__fmaf_rn(b, r.y, __fmul_rn(a, r.x)) * scale);
    }
}

bool valid_vision_phases(const Tensor& p, int d, int t) {
    return aligned_to(p.data, 8) && p.dtype == DType::FP32 && p.ne[0] == d && p.ne[1] == t &&
           p.ne[2] == 1 && p.ne[3] == 1 && p.is_contiguous();
}

template <int D>
__global__ void vision_precompute(const int* pos, float theta, float2* rot, int tokens) {
    constexpr int half = D / 2, quart = D / 4;
    const int row = blockIdx.x * 4 + threadIdx.x / half, i = threadIdx.x % half;
    if (row >= tokens) return;
    int axis = i < quart ? 0 : 1, j = i < quart ? i : i - quart;
    float freq = powf(theta, -4.f * float(j) / float(D));
    float s, c;
    sincosf(float(pos[row * 2 + axis]) * freq, &s, &c);
    rot[std::int64_t(row) * half + i] = make_float2(s, c);
}

// One warp per head. The norm trees are independent, and both rotary
// projections can keep their original inputs live across the barrier.
template <int D, bool Cached = false>
__global__ void vision_head_warp(const __grid_constant__ QkvParams p,
                                 const float2* phases = nullptr) {
    constexpr int half = D / 2, quart = D / 4;
    int lane = threadIdx.x & 31;
    int t    = Cached ? blockIdx.y : blockIdx.x;
    int head = (Cached ? blockIdx.x : blockIdx.y) * kTileHeads + threadIdx.x / 32;
    __shared__ float2 rotation[half];
    float2 pairs[(half + 31) / 32];
    if constexpr (Cached) {
#pragma unroll
        for (int j = 0; j < (half + 31) / 32; ++j) {
            const int i = lane + j * 32;
            if (i < half) pairs[j] = phases[std::int64_t(t) * half + i];
        }
    }
    float x[3][3] = {};
    float inv[3], total[3] = {};
#pragma unroll
    for (int k = 0; k < 3; k++) {
        if (Cached || head < p.heads) {
            const auto* src = p.src[k] + std::int64_t(t) * p.src_stride[k] + std::int64_t(head) * D;
#pragma unroll
            for (int j = 0; j < (D + 31) / 32; j++) {
                if (lane + j * 32 < D) {
                    x[k][j] = __bfloat162float(src[lane + j * 32]);
                    total[k] += x[k][j] * x[k][j];
                }
            }
        }
    }
    if constexpr (!Cached) {
        if (threadIdx.x < half) {
            const int i = threadIdx.x, axis = i < quart ? 0 : 1, j = i < quart ? i : i - quart;
            const float f = powf(p.theta, -4.f * float(j) / float(D));
            float s, c;
            sincosf(float(p.positions[2 * t + axis]) * f, &s, &c);
            rotation[i] = make_float2(s, c);
        }
    }
#pragma unroll
    for (int k = 0; k < 3; k++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) total[k] += __shfl_xor_sync(0xffffffffU, total[k], o);
        inv[k] = rsqrtf(total[k] / float(D) + p.eps);
    }
    if constexpr (!Cached) {
        __syncthreads();
        if (head >= p.heads) return;
    }
    const auto at = (std::int64_t(t) * p.heads + head) * D;
#pragma unroll
    for (int j = 0; j < (D + 31) / 32; j++)
        if (lane + j * 32 < D) p.out[2][at + lane + j * 32] = __float2bfloat16(x[2][j] * inv[2]);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        float hi = x[k][1], tail = 0.f;
        if constexpr (D == 72) {
            // Pair i with i+36. The last four lanes wrap into the
            // third register. Four more pairs use its upper lanes.
            hi   = __shfl_sync(0xffffffffU, lane < 4 ? x[k][2] : x[k][1], (lane + 4) & 31);
            tail = __shfl_sync(0xffffffffU, x[k][2], (lane + 4) & 31);
        }
        auto* const dst   = p.out[k] + at;
        const auto* w     = p.weight[k];
        const float scale = k == 0 ? p.q_scale : 1.f;
#pragma unroll
        for (int j = 0; j < (half + 31) / 32; j++) {
            const int i = lane + j * 32;
            if (i < half) {
                const float a  = x[k][j] * inv[k] * __bfloat162float(w[i]);
                const float b  = (j ? tail : hi) * inv[k] * __bfloat162float(w[i + half]);
                const float2 r = Cached ? pairs[j] : rotation[i];
                dst[i]         = __float2bfloat16(__fmaf_rn(a, r.y, -__fmul_rn(b, r.x)) * scale);
                dst[i + half]  = __float2bfloat16(__fmaf_rn(b, r.y, __fmul_rn(a, r.x)) * scale);
            }
        }
    }
}

constexpr int kPoolThreads = 256;

// A full set of feature stripes can stay in registers through the reduction.
// The general window stores the standardized row in dynamic shared memory.
template <int Stripes = 0>
__global__ void __launch_bounds__(kPoolThreads)
    vision_pool_kernel(const __nv_bfloat16* __restrict__ x, int hidden, int width,
                       int runtime_kernel, int out_width, const __nv_bfloat16* __restrict__ bias,
                       const __nv_bfloat16* __restrict__ scale, float root, float eps,
                       __nv_bfloat16* __restrict__ out) {
    constexpr int steps = Stripes ? Stripes : 1;
    const int kernel    = Stripes ? 3 : runtime_kernel;
    using Index         = std::conditional_t<Stripes != 0, int, std::int64_t>;
    float values[steps];
    extern __shared__ float row[];
    __shared__ float partial[kPoolThreads / 32];
    const int n =
        static_cast<int>(blockIdx.x) + (Stripes ? static_cast<int>(blockIdx.y) * out_width : 0);
    const int ny       = Stripes ? static_cast<int>(blockIdx.y) : n / out_width;
    const int nx       = Stripes ? static_cast<int>(blockIdx.x) : n - ny * out_width;
    const float inv_k2 = 1.0F / static_cast<float>(kernel * kernel);
    float ss           = 0.0F;
#pragma unroll steps
    for (int i = 0, d = static_cast<int>(threadIdx.x); Stripes ? i < Stripes : d < hidden;
         ++i, d += kPoolThreads) {
        if constexpr (Stripes) {
            if (i + 1 == Stripes && d >= hidden) continue;
        }
        float acc = 0.0F;
        for (int dy = 0; dy < kernel; ++dy) {
            const Index base = static_cast<Index>(kernel * ny + dy) * width + kernel * nx;
            for (int dx = 0; dx < kernel; ++dx) {
                acc += __bfloat162float(x[(base + dx) * hidden + d]);
            }
        }
        const float m = __bfloat162float(__float2bfloat16(acc * inv_k2));
        const float s = __bfloat162float(__float2bfloat16(
            (m * root - __bfloat162float(bias[d])) * __bfloat162float(scale[d])));
        if constexpr (Stripes)
            values[i] = s;
        else
            row[d] = s;
        ss += s * s;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ss += __shfl_xor_sync(0xffffffffU, ss, o); }
    if ((threadIdx.x & 31) == 0) { partial[threadIdx.x >> 5] = ss; }
    __syncthreads();
    float total = 0.0F;
#pragma unroll
    for (int i = 0; i < kPoolThreads / 32; ++i) { total += partial[i]; }
    const float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
#pragma unroll steps
    for (int i = 0, d = static_cast<int>(threadIdx.x); Stripes ? i < Stripes : d < hidden;
         ++i, d += kPoolThreads) {
        if (!Stripes || i + 1 < Stripes || d < hidden)
            out[static_cast<Index>(n) * hidden + d] =
                __float2bfloat16((Stripes ? values[i] : row[d]) * inv);
    }
}

void require_axial_inputs(const Tensor& table, int width, const Tensor& positions, const Tensor& x,
                          const char* op) {
    const int hidden = x.ne[0], patches = x.ne[1];
    require(contiguous_bf16(x) && hidden > 0 && patches > 0 && x.ne[2] == 1 && x.ne[3] == 1,
            std::string(op) + ": x must be contiguous BF16 [H, patches]");
    require(contiguous_bf16(table) && table.ne[0] == hidden && table.ne[1] > 0 &&
                table.ne[1] % 2 == 0 && table.ne[2] == 1 && table.ne[3] == 1,
            std::string(op) + ": table must be contiguous BF16 [H, 2*S]");
    const int side = table.ne[1] / 2;
    require(width > 0 && patches % width == 0 && width <= side && patches / width <= side,
            std::string(op) + ": invalid raster grid");
    require(positions.dtype == DType::I32 && positions.data != nullptr &&
                positions.is_contiguous() && positions.ne[0] == 2 && positions.ne[1] == patches &&
                positions.ne[2] == 1 && positions.ne[3] == 1,
            std::string(op) + ": positions must be contiguous I32 [2, patches]");
    require(!overlaps(x, positions) && !overlaps(x, table) && !overlaps(positions, table),
            std::string(op) + ": overlapping tensors");
}

} // namespace

void gemma4_vision_add_position(const Tensor& table, std::int32_t width, Tensor& positions,
                                Tensor& x, cudaStream_t stream) {
    constexpr const char* op = "gemma4_vision_add_position";
    const int hidden         = x.ne[0];
    const int patches        = x.ne[1];
    require_axial_inputs(table, width, positions, x, op);
    const int side = table.ne[1] / 2;
    const auto addresses =
        reinterpret_cast<std::uintptr_t>(table.data) | reinterpret_cast<std::uintptr_t>(x.data);
    const int rows    = patches / width;
    const bool direct = width <= 65535 && rows <= 65535;
    const auto launch = [&]<class Value, bool Stripe = false>() {
        const int features  = hidden / int(sizeof(Value) / sizeof(__nv_bfloat16));
        const int block     = Stripe ? 128 : 32 * std::min(8, 1 + (features - 1) / 32);
        constexpr int tiles = kPatchesPerBlock<Value, Stripe>;
        const int columns   = 1 + (width - 1) / tiles;
        const dim3 grid(Stripe ? 1 : 1 + (features - 1) / block, std::min(columns, 65535),
                        std::min(rows, 65535));
        vision_add_position_kernel<Value, Stripe><<<grid, dim3(block, tiles), 0, stream>>>(
            static_cast<const Value*>(table.data), side, width, rows, features,
            static_cast<std::int32_t*>(positions.data), static_cast<Value*>(x.data));
    };
    if (direct && hidden >= 256 && hidden % 8 == 0 &&
        (addresses & (alignof(Bf16x8Pack) - 1)) == 0) {
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 75
        // NINFERNO-SPECIAL(arch:sm70): fewer live BF16 conversions per lane.
        // Recheck the vector route if the compiler changes how these lower.
        launch.template operator()<Bf16PairPack<1>, true>();
#else
        launch.template operator()<Bf16x8Pack>();
#endif
    } else if (direct && hidden % 2 == 0 && (addresses & (alignof(__nv_bfloat162) - 1)) == 0) {
        launch.template operator()<Bf16PairPack<1>>();
    } else {
        launch.template operator()<__nv_bfloat16>();
    }
    check_launch(op);
}

bool try_gemma4_vision_position_norm(const Tensor& table, std::int32_t width, Tensor& positions,
                                     Tensor& x, const Tensor& gain, float eps, Tensor& normalized,
                                     cudaStream_t stream) {
    const int d = x.ne[0], patches = x.ne[1];
    // Larger residual planes can favor the standalone vector gather.
    if (d < 768 || d > 1536 || d % 128 || std::int64_t(d) * patches > 3 * (1 << 20) || width < 1 ||
        width > 65535 || patches / width > 65535)
        return false;
    constexpr const char* op = "gemma4_vision_position_norm";
    require_axial_inputs(table, width, positions, x, op);
    const auto inputs = reinterpret_cast<std::uintptr_t>(table.data) |
                        reinterpret_cast<std::uintptr_t>(x.data) |
                        reinterpret_cast<std::uintptr_t>(gain.data) |
                        reinterpret_cast<std::uintptr_t>(normalized.data);
    if ((inputs & 3u) || reinterpret_cast<std::uintptr_t>(positions.data) % 8 ||
        !std::isfinite(eps) || eps <= 0 || !contiguous_bf16(gain) || gain.ne[0] != d ||
        gain.numel() != d || !contiguous_bf16(normalized) || normalized.ne[0] != d ||
        normalized.ne[1] != patches || normalized.ne[2] != 1 || normalized.ne[3] != 1 ||
        overlaps(gain, x) || overlaps(gain, positions) || overlaps(normalized, x) ||
        overlaps(normalized, table) || overlaps(normalized, positions) ||
        overlaps(normalized, gain))
        return false;
    auto kernel = d <= 1024 ? vision_position_norm_kernel<2> : vision_position_norm_kernel<3>;
    kernel<<<dim3(width, patches / width), 256, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(table.data), table.ne[1] / 2, d,
        static_cast<std::int32_t*>(positions.data), static_cast<__nv_bfloat162*>(x.data),
        static_cast<const __nv_bfloat162*>(gain.data), eps,
        static_cast<__nv_bfloat162*>(normalized.data));
    check_launch(op);
    return true;
}

bool try_gemma4_vision_phases(const Tensor& positions, std::int32_t heads, float theta,
                              Tensor& phases, cudaStream_t stream) {
    const int d = phases.ne[0], t = phases.ne[1];
    if ((d != 64 && d != 72) || t < 1 || t > 65535 || heads < kTileHeads ||
        heads % kTileHeads != 0 || heads > 65535 * kTileHeads || !std::isfinite(theta) ||
        theta <= 0 || positions.dtype != DType::I32 || positions.data == nullptr ||
        !positions.is_contiguous() || positions.numel() != 2 * t ||
        !valid_vision_phases(phases, d, t) || overlaps(phases, positions))
        return false;
    const auto& device = device_class();
    // Q, K, V, their outputs and the phase table should fit comfortably
    // in L2. For streaming grids loading the table can lose to recompute.
    if (std::int64_t(t) * heads < 16 * device.sms ||
        std::size_t(t) * d * (12 * heads + 4) > class_l2_bytes(device) * 3 / 4)
        return false;
    const auto launch = [&]<int D>() {
        vision_precompute<D>
            <<<(t + 3) / 4, 2 * D, 0, stream>>>(static_cast<const std::int32_t*>(positions.data),
                                                theta, static_cast<float2*>(phases.data), t);
    };
    if (d == 64)
        launch.template operator()<64>();
    else
        launch.template operator()<72>();
    check_launch("try_gemma4_vision_phases");
    return true;
}

void gemma4_vision_qkv_prepare(const Tensor& q_src, const Tensor& k_src, const Tensor& v_src,
                               std::int32_t head_dim, const Tensor& positions,
                               const Tensor& q_weight, const Tensor& k_weight, float eps,
                               float theta, float q_scale, Tensor& q_out, Tensor& k_out,
                               Tensor& v_out, cudaStream_t stream) {
    gemma4_vision_qkv_prepare(q_src, k_src, v_src, head_dim, positions, q_weight, k_weight, eps,
                              theta, q_scale, q_out, k_out, v_out, stream, nullptr);
}

void gemma4_vision_qkv_prepare(const Tensor& q_src, const Tensor& k_src, const Tensor& v_src,
                               std::int32_t head_dim, const Tensor& positions,
                               const Tensor& q_weight, const Tensor& k_weight, float eps,
                               float theta, float q_scale, Tensor& q_out, Tensor& k_out,
                               Tensor& v_out, cudaStream_t stream, const Tensor* phases) {
    constexpr const char* op = "gemma4_vision_qkv_prepare";
    require(head_dim >= 4 && head_dim <= 256 && head_dim % 4 == 0,
            std::string(op) + ": head_dim must be a multiple of 4 in [4, 256]");
    require(std::isfinite(eps) && eps > 0 && std::isfinite(theta) && theta > 0 &&
                std::isfinite(q_scale),
            std::string(op) + ": eps and theta must be positive and finite, q_scale finite");
    const std::int32_t rows   = q_src.ne[0];
    const std::int32_t tokens = q_src.ne[1];
    require(rows > 0 && rows % head_dim == 0 && tokens > 0,
            std::string(op) + ": q_src must be [heads*D, T]");
    const std::int32_t heads = rows / head_dim;
    const Tensor* sources[3] = {&q_src, &k_src, &v_src};
    QkvParams p{};
    for (int i = 0; i < 3; ++i) {
        const Tensor& s = *sources[i];
        require(s.dtype == DType::BF16 && s.data != nullptr && s.ne[0] == rows &&
                    s.ne[1] == tokens && s.ne[2] == 1 && s.ne[3] == 1 && s.nb[0] == 2 &&
                    s.nb[1] % 2 == 0 && s.nb[1] >= static_cast<std::int64_t>(rows) * 2,
                std::string(op) + ": sources must be BF16 [heads*D, T] with contiguous features");
        p.src[i]        = static_cast<const __nv_bfloat16*>(s.data);
        p.src_stride[i] = s.nb[1] / 2;
    }
    Tensor* outputs[3] = {&q_out, &k_out, &v_out};
    for (int i = 0; i < 3; ++i) {
        const Tensor& o = *outputs[i];
        require(contiguous_bf16(o) && o.ne[0] == head_dim && o.ne[1] == heads &&
                    o.ne[2] == tokens && o.ne[3] == 1,
                std::string(op) + ": outputs must be contiguous BF16 [D, heads, T]");
        p.out[i] = static_cast<__nv_bfloat16*>(o.data);
    }
    require(contiguous_bf16(q_weight) && q_weight.numel() == head_dim &&
                contiguous_bf16(k_weight) && k_weight.numel() == head_dim,
            std::string(op) + ": q_weight and k_weight must be contiguous BF16 [D]");
    require(positions.dtype == DType::I32 && positions.data != nullptr &&
                positions.is_contiguous() && positions.numel() == 2 * std::int64_t(tokens),
            std::string(op) + ": positions must be contiguous I32 [2, T]");
    p.weight[0] = static_cast<const __nv_bfloat16*>(q_weight.data);
    p.weight[1] = static_cast<const __nv_bfloat16*>(k_weight.data);
    p.positions = static_cast<const std::int32_t*>(positions.data);
    p.head_dim  = head_dim;
    p.heads     = heads;
    p.tokens    = tokens;
    p.eps       = eps;
    p.theta     = theta;
    p.q_scale   = q_scale;
    if ((head_dim == 64 || head_dim == 72) && heads <= 65535 * kTileHeads) {
        const dim3 grid(tokens, (heads + kTileHeads - 1) / kTileHeads);
        // Keep separate Q, K and V warps on small grids. The compact tile
        // needs enough independent heads to cover the rotation latency.
        const bool compact = std::int64_t(tokens) * heads >= 16 * device_class().sms;
        const auto tile    = [&]<int D>() {
            if (phases && compact && tokens <= 65535 && heads % kTileHeads == 0) {
                require(valid_vision_phases(*phases, D, tokens) && !overlaps(*phases, q_out) &&
                               !overlaps(*phases, k_out) && !overlaps(*phases, v_out),
                           "invalid vision phase table");
                vision_head_warp<D, true>
                    <<<dim3(heads / kTileHeads, tokens), kTileHeads * 32, 0, stream>>>(
                        p, static_cast<const float2*>(phases->data));
            } else if (compact)
                vision_head_warp<D><<<grid, kTileHeads * 32, 0, stream>>>(p);
            else
                vision_head_tile<D><<<grid, kTileHeads * 96, 0, stream>>>(p);
        };
        if (head_dim == 64)
            tile.template operator()<64>();
        else
            tile.template operator()<72>();
        return check_launch(op);
    }
    const std::int64_t warps = std::int64_t(tokens) * heads * 3;
    const auto blocks        = static_cast<unsigned>((warps + kQkvWarps - 1) / kQkvWarps);
    vision_qkv_kernel<<<blocks, kQkvWarps * 32, 0, stream>>>(p);
    check_launch(op);
}

void gemma4_vision_pool(const Tensor& x, std::int32_t width, std::int32_t kernel,
                        const Tensor& std_bias, const Tensor& std_scale, float root, float eps,
                        Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "gemma4_vision_pool";
    require(contiguous_bf16(x) && x.ne[2] == 1 && x.ne[3] == 1,
            std::string(op) + ": x must be contiguous BF16 [H, patches]");
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t patches = x.ne[1];
    require(hidden > 0 && hidden <= 8192, std::string(op) + ": H must be in [1, 8192]");
    require(kernel > 0 && width > 0 && width % kernel == 0 && patches % width == 0 &&
                (patches / width) % kernel == 0,
            std::string(op) + ": the patch grid must be whole k x k cells");
    const std::int32_t out_width = width / kernel;
    const std::int32_t tokens    = out_width * (patches / width / kernel);
    require(contiguous_bf16(out) && out.ne[0] == hidden && out.ne[1] == tokens && out.ne[2] == 1 &&
                out.ne[3] == 1,
            std::string(op) + ": out must be contiguous BF16 [H, soft tokens]");
    require(contiguous_bf16(std_bias) && std_bias.numel() == hidden &&
                contiguous_bf16(std_scale) && std_scale.numel() == hidden,
            std::string(op) + ": std_bias and std_scale must be contiguous BF16 [H]");
    require(std::isfinite(root) && root > 0 && std::isfinite(eps) && eps > 0,
            std::string(op) + ": root and eps must be positive and finite");
    const auto launch = [&]<int Stripes>() {
        const auto shared = Stripes ? 0 : static_cast<std::size_t>(hidden) * sizeof(float);
        const dim3 grid   = Stripes ? dim3(out_width, tokens / out_width) : dim3(tokens);
        vision_pool_kernel<Stripes><<<grid, kPoolThreads, shared, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), hidden, width, kernel, out_width,
            static_cast<const __nv_bfloat16*>(std_bias.data),
            static_cast<const __nv_bfloat16*>(std_scale.data), root, eps,
            static_cast<__nv_bfloat16*>(out.data));
    };
    // Bound the 2-D grid and every linear offset of the register path.
    const bool direct =
        kernel == 3 && tokens / out_width <= 65535 && x.numel() <= std::numeric_limits<int>::max();
    switch (direct ? (hidden + kPoolThreads - 1) / kPoolThreads : 0) {
    case 4:
        launch.template operator()<4>();
        break;
    case 5:
        launch.template operator()<5>();
        break;
    case 6:
        launch.template operator()<6>();
        break;
    default:
        launch.template operator()<0>();
    }
    check_launch(op);
}

} // namespace ninferno::ops
