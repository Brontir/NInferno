#pragma once

// ninferno::ops - RMSNorm kernels over contiguous BF16 rows.

#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ninferno::ops {

enum class RmsEpilogue {
    Offset,
    Plain,
    Gated,        // * SiLU(z)
    GatedSigmoid, // * sigmoid(z) (Qwen4's GatedDeltaNet output gate)
};

__host__ __device__ constexpr bool rms_gated(RmsEpilogue epilogue) {
    return epilogue == RmsEpilogue::Gated || epilogue == RmsEpilogue::GatedSigmoid;
}

template <RmsEpilogue Epilogue>
__device__ __forceinline__ float rmsnorm_epilogue(float x, float inv, float weight, float z) {
    if constexpr (Epilogue == RmsEpilogue::Offset) { weight += 1.0f; }
    float value = x * inv * weight;
    if constexpr (Epilogue == RmsEpilogue::Gated) { value *= silu(z); }
    if constexpr (Epilogue == RmsEpilogue::GatedSigmoid) { value *= 1.0f / (1.0f + __expf(-z)); }
    return value;
}


// Fast geometry for D in {64, 128, 192, 256}. One warp owns one row, keeps the input in
// registers, and uses only warp shuffles for the reduction. Block is a scheduling choice rather
// than part of the row geometry. With `groups` > 0 the rows are `heads` heads per token and head
// g * (heads / groups) + j is written at j * groups + g (llama.cpp's tiled value-head order).
template <RmsEpilogue Epilogue, int Block, bool Prefetch, int FixedD = 0, bool Tiled = false>
__launch_bounds__(Block) __global__
    void rmsnorm_warp_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                    const __nv_bfloat162* z, __nv_bfloat162* out,
                                    std::int32_t input_d, std::int64_t rows, float eps,
                                    std::int32_t heads, std::int32_t groups) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Launched as a programmatic dependent itself where the launcher says so: its CTAs are then
    // resident when the producer of x finishes instead of being dispatched after it. A no-op for
    // a stream-ordered launch.
    pdl::wait_for_dependencies();
    const int d = FixedD ? FixedD : input_d;
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock   = Block / kWarpSize;
    constexpr int kMaxPairsPerLane = 4;
    const int lane                 = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp                 = static_cast<int>(threadIdx.x) / kWarpSize;
    // The launcher bounds all row indices to INT_MAX. Nearby CTAs touch
    // adjacent input heads of the same token before moving to the next.
    const unsigned group   = blockIdx.y * kWarpsPerBlock + warp;
    const unsigned base    = blockIdx.z * static_cast<unsigned>(heads);
    const std::int64_t row = Tiled ? base + group * gridDim.x + blockIdx.x
                                   : static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const int pairs             = d / 2;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    std::int64_t out_row        = row;
    if constexpr (Tiled) {
        static_assert(rms_gated(Epilogue) && FixedD == 128);
        out_row = base + blockIdx.x * static_cast<unsigned>(groups) + group;
    } else if (groups > 0) {
        const std::int64_t token = row / heads;
        const int head           = static_cast<int>(row - token * heads);
        const int per            = heads / groups;
        out_row                  = token * heads + (head % per) * groups + head / per;
    }
    const std::int64_t out_base = out_row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[kMaxPairsPerLane];
    __nv_bfloat162 weights[kMaxPairsPerLane];
    __nv_bfloat162 gates[kMaxPairsPerLane];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            values[k] = x[row_base + pair];
            if constexpr (Prefetch) {
                weights[k] = weight[pair];
                if constexpr (rms_gated(Epilogue)) { gates[k] = z[row_base + pair]; }
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    sum       = warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(d) + eps) : 0.0f;
    inv       = __shfl_sync(kFullWarpMask, inv, 0);

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            const float2 xf = __bfloat1622float2(values[k]);
            __nv_bfloat162 w_pair;
            __nv_bfloat162 z_pair{};
            if constexpr (Prefetch) {
                w_pair = weights[k];
                if constexpr (rms_gated(Epilogue)) { z_pair = gates[k]; }
            } else {
                w_pair = weight[pair];
                if constexpr (rms_gated(Epilogue)) { z_pair = z[row_base + pair]; }
            }
            const float2 wf = __bfloat1622float2(w_pair);
            float2 zf{0.0f, 0.0f};
            if constexpr (rms_gated(Epilogue)) { zf = __bfloat1622float2(z_pair); }
            out[out_base + pair] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
        }
    }
}

// Implements: include/ninferno/ops/rmsnorm.h
// Match: aligned contiguous BF16, plain epilogue, D=128, sm_120a.
// Algorithm assumptions: exactly two BF16x2 values per lane; one warp owns one logical row.
template <RmsEpilogue Epilogue, int Block>
__launch_bounds__(Block) __global__
    void rmsnorm_d128_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                    const __nv_bfloat162* z, __nv_bfloat162* out, std::int64_t rows,
                                    float eps) {
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock = Block / kWarpSize;
    constexpr int kPairsPerRow   = 64;
    const int lane               = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp               = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t row       = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = lane;
    const int pair1             = lane + kWarpSize;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    float sum                   = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    sum                         = warp_reduce_sum(sum);
    float inv                   = lane == 0 ? rsqrtf(sum * (1.0f / 128.0f) + eps) : 0.0f;
    inv                         = __shfl_sync(kFullWarpMask, inv, 0);

    const float2 w0 = __bfloat1622float2(weight[pair0]);
    const float2 w1 = __bfloat1622float2(weight[pair1]);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (rms_gated(Epilogue)) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

// A plain two-plane norm consumes the rounded BF16 sum. No residual
// is published when only the normalized rows are live.
template <bool Add>
__device__ __forceinline__ __nv_bfloat162 rms_input(const __nv_bfloat162* x,
                                                    const __nv_bfloat162* branch,
                                                    std::int64_t index) {
    if constexpr (!Add) return x[index];
    const auto a = __bfloat1622float2(x[index]);
    const auto b = __bfloat1622float2(branch[index]);
    return __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
}

// One CTA per row on a short grid. Retain the converted pairs through the reduction.
// Each lane reads all eight partials so no CTA barrier is needed after the inverse.
template <int D>
__launch_bounds__(256) __global__
    void rmsnorm_offset_short_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                     __nv_bfloat162* out, float eps) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    constexpr int kBlock = 256;
    static_assert(D % (2 * kBlock) == 0 && kBlock == 8 * kWarpSize);
    constexpr int kPasses   = D / (2 * kBlock);
    const int tid           = static_cast<int>(threadIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * (D / 2);
    float2 values[kPasses];
    __nv_bfloat162 gains[kPasses];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kPasses; ++k) {
        const int pair = tid + k * kBlock;
        const float2 v = __bfloat1622float2(x[base + pair]);
        values[k]      = v;
        gains[k]       = weight[pair];
        sum += v.x * v.x + v.y * v.y;
    }

    __shared__ __align__(16) float sums[8];
    sum = warp_reduce_sum(sum);
    if (tid % kWarpSize == 0) sums[tid / kWarpSize] = sum;
    __syncthreads();
    float4 a, b;
    memcpy(&a, sums, sizeof(a));
    memcpy(&b, sums + 4, sizeof(b));
    // Same pairings as lane zero of warp_reduce_sum<8> at distances 4, 2 and 1.
    const float total = ((a.x + b.x) + (a.z + b.z)) + ((a.y + b.y) + (a.w + b.w));
    const float inv   = rsqrtf(total / static_cast<float>(D) + eps);

    constexpr auto ep = RmsEpilogue::Offset;
#pragma unroll
    for (int k = 0; k < kPasses; ++k) {
        const float2 v               = values[k];
        const float2 w               = __bfloat1622float2(gains[k]);
        out[base + tid + k * kBlock] = __floats2bfloat162_rn(
            rmsnorm_epilogue<ep>(v.x, inv, w.x, 0.0f), rmsnorm_epilogue<ep>(v.y, inv, w.y, 0.0f));
    }
}

// Four BF16 values per lane. Keep an independent sum for each original
// BF16 pair. The two half-warps reproduce two logical 32-lane reductions
// at distances 16, 8, 4 and 2, then each lane adds its neighbor locally.
template <int Passes>
__launch_bounds__(128) __global__
    void rmsnorm_ragged_short_kernel(const uint2* x, const uint2* weight, uint2* out, int d,
                                     float eps) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid = threadIdx.x, packs = d / 4;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * packs;
    float2 values[Passes][2], gains[Passes][2];
    float sum[2]{};
#pragma unroll
    for (int k = 0; k < Passes; ++k) {
        const int i = k * 128 + tid;
        if (k + 1 == Passes && i >= packs) continue;
        const uint2 xv = x[base + i], wv = weight[i];
        __nv_bfloat162 a[2], b[2];
        memcpy(a, &xv, sizeof(xv));
        memcpy(b, &wv, sizeof(wv));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 v = __bfloat1622float2(a[j]);
            values[k][j]   = v;
            gains[k][j]    = __bfloat1622float2(b[j]);
            sum[j] += v.x * v.x + v.y * v.y;
        }
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sum[j] += __shfl_down_sync(kFullWarpMask, sum[j], offset, 16);
        }
    }
    __shared__ __align__(16) float sums[8];
    if (tid % 16 == 0) sums[tid / 16] = sum[0] + sum[1];
    __syncthreads();
    float4 a, b;
    memcpy(&a, sums, sizeof(a));
    memcpy(&b, sums + 4, sizeof(b));
    const float total = ((a.x + b.x) + (a.z + b.z)) + ((a.y + b.y) + (a.w + b.w));
    const float inv   = rsqrtf(total / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < Passes; ++k) {
        const int i = k * 128 + tid;
        if (k + 1 == Passes && i >= packs) continue;
        __nv_bfloat162 y[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 v = values[k][j], w = gains[k][j];
            y[j] = __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
        }
        uint2 packed;
        memcpy(&packed, y, sizeof(packed));
        out[base + i] = packed;
    }
}

struct RmsContinuation {
    __nv_bfloat162* frame;
    __nv_bfloat162* slots;
    const std::int32_t* destinations;
};

// Fast geometry for wide rows. One CTA owns one row and keeps up to MaxPairsPerThread BF16x2
// values per lane. Ragged: the pairs are not a multiple of Block (Gemma 4 26B's 2816, gpt-oss's
// 2880, Nemotron's 2688) and the last pass is bounds-checked per lane; it is a separate
// instantiation because the check costs registers that the even widths' occupancy needs.
template <RmsEpilogue Epilogue, int Block, int MaxPairsPerThread, bool Prefetch, int FixedD = 0,
          bool Ragged = false, bool Pitched = false, bool Add = false, bool FinalCheck = false,
          class Output = __nv_bfloat162*>
__launch_bounds__(Block) __global__
    void rmsnorm_cta_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                   const __nv_bfloat162* z, Output out, std::int32_t input_d,
                                   std::int64_t rows_or_pitch, float eps) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Launched as a programmatic dependent itself where the launcher says so: its CTAs are then
    // resident when the producer of x finishes instead of being dispatched after it. A no-op for
    // a stream-ordered launch.
    pdl::wait_for_dependencies();
    const int d = FixedD ? FixedD : input_d;
    static_assert(Block % kWarpSize == 0);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if constexpr (Pitched) {
        static_assert(Epilogue == RmsEpilogue::Plain);
        // One independent plane per grid row. Only the input has gaps.
        x += blockIdx.y * rows_or_pitch;
        if constexpr (Add) z += blockIdx.y * rows_or_pitch;
        out += static_cast<std::int64_t>(blockIdx.y) * gridDim.x * (d / 2);
    } else if (row >= rows_or_pitch) {
        return;
    }

    const int pairs             = d / 2;
    const int pairs_per_thread  = pairs / Block;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    // With an exact pass count only the final pair per thread may be absent.
    static_assert(!Add || Pitched);
    __nv_bfloat162 values[MaxPairsPerThread];
    // Neither the weight nor the gate depends on the sum of squares, so under Prefetch both
    // are issued in the same pass as x and the two trips to memory overlap instead of running
    // back to back across the reduction. They cost registers, so the launcher turns this off
    // once the grid is wide enough that occupancy is worth more than the overlap.
    __nv_bfloat162 weights[MaxPairsPerThread];
    __nv_bfloat162 gates[MaxPairsPerThread];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (FinalCheck ? k + 1 < MaxPairsPerThread || pair < pairs
                       : (Ragged ? pair < pairs : k < pairs_per_thread)) {
            values[k] = rms_input<Add>(x, z, row_base + pair);
            if constexpr (Prefetch) {
                weights[k] = weight[pair];
                if constexpr (rms_gated(Epilogue)) { gates[k] = z[row_base + pair]; }
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inv_shared;
    const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_shared;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (FinalCheck ? k + 1 < MaxPairsPerThread || pair < pairs
                       : (Ragged ? pair < pairs : k < pairs_per_thread)) {
            const float2 xf = __bfloat1622float2(values[k]);
            __nv_bfloat162 w_pair;
            __nv_bfloat162 z_pair{};
            if constexpr (Prefetch) {
                w_pair = weights[k];
                if constexpr (rms_gated(Epilogue)) { z_pair = gates[k]; }
            } else {
                w_pair = weight[pair];
                if constexpr (rms_gated(Epilogue)) { z_pair = z[row_base + pair]; }
            }
            const float2 wf = __bfloat1622float2(w_pair);
            float2 zf{0.0f, 0.0f};
            if constexpr (rms_gated(Epilogue)) { zf = __bfloat1622float2(z_pair); }
            const auto result =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
            if constexpr (std::is_same_v<Output, RmsContinuation>) {
                static_assert(Epilogue == RmsEpilogue::Offset && !Pitched);
                const auto dest                = static_cast<std::int64_t>(out.destinations[row]);
                out.frame[row_base + pair]     = result;
                out.slots[dest * pairs + pair] = result;
            } else {
                out[row_base + pair] = result;
            }
        }
    }
}

// Implements: include/ninferno/ops/rmsnorm.h
// Match: aligned BF16 planes, plain epilogue, D=2048.
// Algorithm assumptions: exactly two BF16x2 values per thread; one 512-thread CTA owns one row.
template <RmsEpilogue Epilogue, bool Pitched = false, bool Add = false>
__launch_bounds__(512) __global__
    void rmsnorm_d2048_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                     const __nv_bfloat162* z, __nv_bfloat162* out,
                                     std::int64_t rows_or_pitch, float eps) {
    constexpr int kBlock       = 512;
    constexpr int kPairsPerRow = 1024;
    const std::int64_t row     = static_cast<std::int64_t>(blockIdx.x);
    if constexpr (Pitched) {
        static_assert(Epilogue == RmsEpilogue::Plain);
        // One independent plane per grid row. Only the input has gaps.
        x += blockIdx.y * rows_or_pitch;
        if constexpr (Add) z += blockIdx.y * rows_or_pitch;
        out += static_cast<std::int64_t>(blockIdx.y) * gridDim.x * kPairsPerRow;
    } else if (row >= rows_or_pitch) {
        return;
    }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = static_cast<int>(threadIdx.x);
    const int pair1             = pair0 + kBlock;
    const __nv_bfloat162 value0 = rms_input<Add>(x, z, row_base + pair0);
    const __nv_bfloat162 value1 = rms_input<Add>(x, z, row_base + pair1);
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    const float local_sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;

    __shared__ float warp_sums[kBlock / kWarpSize];
    __shared__ float inv_shared;
    const float sum = block_reduce_sum<kBlock>(local_sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum * (1.0f / 2048.0f) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    const float2 w0 = __bfloat1622float2(weight[pair0]);
    const float2 w1 = __bfloat1622float2(weight[pair1]);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (rms_gated(Epilogue)) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

// Scalar rows up to two elements per thread. Keep x and its gain across the reduction.
template <RmsEpilogue Epilogue>
__launch_bounds__(256) __global__
    void rmsnorm_narrow_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                               const __nv_bfloat16* z, __nv_bfloat16* out, std::int32_t d,
                               std::int64_t rows, float eps) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Launched as a programmatic dependent itself where the launcher says so: its CTAs are then
    // resident when the producer of x finishes instead of being dispatched after it. A no-op for
    // a stream-ordered launch.
    pdl::wait_for_dependencies();
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t base = row * static_cast<std::int64_t>(d);
    float values[2], weights[2];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = threadIdx.x + 256 * i;
        if (col < d) {
            values[i]  = __bfloat162float(x[base + col]);
            weights[i] = __bfloat162float(weight[col]);
            sum += values[i] * values[i];
        }
    }

    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= kWarpSize; stride >>= 1) {
        if (threadIdx.x < stride) { scratch[threadIdx.x] += scratch[threadIdx.x + stride]; }
        __syncthreads();
    }

    if (threadIdx.x < kWarpSize) {
        const float total = warp_reduce_sum(scratch[threadIdx.x]);
        if (threadIdx.x == 0) scratch[0] = total;
    }
    __syncthreads();
    const float inv = rsqrtf(scratch[0] / static_cast<float>(d) + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = threadIdx.x + 256 * i;
        if (col < d) {
            float gate = 0.0F;
            if constexpr (rms_gated(Epilogue)) gate = __bfloat162float(z[base + col]);
            out[base + col] =
                __float2bfloat16_rn(rmsnorm_epilogue<Epilogue>(values[i], inv, weights[i], gate));
        }
    }
}

// Functional fallback outside the aligned fast domains. It intentionally favors a simple complete
// implementation over another family of shape-specific paths.
template <RmsEpilogue Epilogue>
__launch_bounds__(256) __global__
    void rmsnorm_generic_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                const __nv_bfloat16* z, __nv_bfloat16* out, std::int32_t d,
                                std::int64_t rows, float eps) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Launched as a programmatic dependent itself where the launcher says so: its CTAs are then
    // resident when the producer of x finishes instead of being dispatched after it. A no-op for
    // a stream-ordered launch.
    pdl::wait_for_dependencies();
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t base = row * static_cast<std::int64_t>(d);
    float sum               = 0.0f;
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const float xv = __bfloat162float(x[base + i]);
        sum += xv * xv;
    }

    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) { scratch[threadIdx.x] += scratch[threadIdx.x + stride]; }
        __syncthreads();
    }

    const float inv = rsqrtf(scratch[0] / static_cast<float>(d) + eps);
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const std::int64_t index = base + i;
        const float xv           = __bfloat162float(x[index]);
        const float wv           = __bfloat162float(weight[i]);
        float zv                 = 0.0f;
        if constexpr (rms_gated(Epilogue)) { zv = __bfloat162float(z[index]); }
        out[index] = __float2bfloat16_rn(rmsnorm_epilogue<Epilogue>(xv, inv, wv, zv));
    }
}

// Preserve the plain RMSNorm row geometry and accumulation order, including
// the four-term reduction for 2048. One CTA owns one source row.
template <bool Concat, bool Dual, bool Add, int Block, int Passes, bool FourTerms = false,
          bool Prefetch = true>
__device__ __forceinline__ void
rmsnorm_transform_row(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                      const __nv_bfloat162* other, const __nv_bfloat162* gain, __nv_bfloat162* out,
                      __nv_bfloat162* second, int d, float eps) {
    const int pairs         = d / 2;
    const std::int64_t row  = blockIdx.x;
    const std::int64_t base = row * pairs;
    const std::int64_t dst  = Concat ? (2 * row + blockIdx.y) * pairs : base;
    if constexpr (Concat) {
        if (blockIdx.y != 0) {
            x      = other;
            weight = gain;
        }
    }
    __nv_bfloat162 values[Passes], weights[Passes];
    __nv_bfloat162 extra[Passes];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + j * Block;
        if (i < pairs) {
            values[j]  = x[base + i];
            weights[j] = weight[i];
            if constexpr (Dual && Prefetch) { extra[j] = gain[i]; }
            if constexpr (Add) {
                const float2 a = __bfloat1622float2(values[j]);
                const float2 b = __bfloat1622float2(other[base + i]);
                values[j]      = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
            }
            const float2 v = __bfloat1622float2(values[j]);
            if constexpr (FourTerms) {
                sum = sum + v.x * v.x + v.y * v.y;
            } else {
                sum += v.x * v.x + v.y * v.y;
            }
        }
    }
    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inv;
    const float total = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv = rsqrtf(total / static_cast<float>(d) + eps); }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + j * Block;
        if (i < pairs) {
            const float2 v = __bfloat1622float2(values[j]);
            const float2 w = __bfloat1622float2(weights[j]);
            out[dst + i]   = __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
            if constexpr (Dual) {
                const float2 q   = __bfloat1622float2(Prefetch ? extra[j] : gain[i]);
                second[base + i] = __floats2bfloat162_rn(v.x * inv * q.x, v.y * inv * q.y);
            }
        }
    }
}

template <auto Mode, int Block, int Passes, bool FourTerms = false, bool Prefetch = true>
__global__ void rmsnorm_transform_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                         const __nv_bfloat162* other, const __nv_bfloat162* gain,
                                         __nv_bfloat162* out, __nv_bfloat162* second, int d,
                                         float eps) {
    rmsnorm_transform_row<Mode == decltype(Mode)::Concat, Mode == decltype(Mode)::Dual,
                          Mode == decltype(Mode)::Add, Block, Passes, FourTerms, Prefetch>(
        x, weight, other, gain, out, second, d, eps);
}

struct RmsPlane {
    const __nv_bfloat162* x;
    const __nv_bfloat162* weight;
    __nv_bfloat162* out;
};

template <int Block, int Passes, bool FourTerms>
__global__ void rmsnorm_three_kernel(RmsPlane first, RmsPlane second, RmsPlane third, int d,
                                     float eps) {
    const RmsPlane p = blockIdx.y == 0 ? first : blockIdx.y == 1 ? second : third;
    rmsnorm_transform_row<false, false, false, Block, Passes, FourTerms>(
        p.x, p.weight, nullptr, nullptr, p.out, nullptr, d, eps);
}

} // namespace ninferno::ops
