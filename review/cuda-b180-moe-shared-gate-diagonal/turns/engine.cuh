// The one-row shared gate, folded in the order of the selected register-MMA schedule.
#include "core/device.h"
#include "ops/generic/generic_gemm.cuh"
#include <cooperative_groups.h>
#include "ops/moe/moe_shared_gate.h"

namespace ninferno::ops::detail::moe {

namespace {

using generic::Bf16Decoder;
using generic::Epilogue;
using generic::store_output;

constexpr int kWarps = 16;
constexpr int kStep  = 4 * Bf16Decoder::kRun;
constexpr int kTurns = 8;

// A warp computes a 16-by-8 fragment. Only its first quad has any live output.
// Keep all B lanes (one quad per token), but share only the first row of A's
// accumulator. This eliminates 15/16 of the partial tile and its reloads.
__global__ __launch_bounds__(kWarps * 32) void single_row_kernel(generic::GemmArgs a) {
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int quad   = lane & 3;
    const int group  = lane >> 2;
    const int start  = blockIdx.y * 8;
    const int tokens = a.tokens - start;
    const int steps  = a.k / kStep;
    const auto* x    = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float2 partial[kWarps][4];

    pdl::wait_for_dependencies();
    if (a.pdl_prefetch != 0 && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int j = 0; j < kTurns; ++j) {
        const int step = warp + j * kWarps;
        if (step < steps) {
            const int at = step * kStep + quad * Bf16Decoder::kRun;
            const uint4 w =
                group == 0 ? Bf16Decoder::load(a, a.row_begin, at).words : make_uint4(0, 0, 0, 0);
            const uint4 v =
                group < tokens
                    ? load_vec<uint4>(x + static_cast<std::int64_t>(start + group) * a.ldx + at)
                    : make_uint4(0, 0, 0, 0);
            mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
            mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
        }
    }
    if (group == 0) partial[warp][quad] = make_float2(c0, c1);
    __syncthreads();
    if (threadIdx.x >= 4) return;

    // Preserve the ascending warp sum, including partially populated last rounds.
    float2 sum = partial[0][quad];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
        const float2 pair = partial[w][quad];
        sum.x += pair.x;
        sum.y += pair.y;
    }
    if (quad * 2 < tokens) store_output<Epilogue::Store>(a, 0, start + quad * 2, sum.x);
    if (quad * 2 + 1 < tokens) store_output<Epilogue::Store>(a, 0, start + quad * 2 + 1, sum.y);
}

#if NINFERNO_BUILD_ARCH >= 75
// An MMA column group and its matching A row are an independent split.
// Only the diagonal blocks contribute to the output.
// For one, two or four columns per split, one warp handles eight,
// four or two of the original sixteen splits, respectively.
template <int Pitch>
__global__ void diagonal_gate(generic::GemmArgs a) {
    constexpr int parallel = 8 / Pitch;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, quad = lane % 4;
    const int weight     = warp * parallel + group;
    const int token      = group % Pitch;
    const int activation = warp * parallel + group / Pitch;
    const int steps      = a.k / kStep;
    const auto* x        = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float partial[kWarps][Pitch];
    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int t = 0; t < kTurns; ++t) {
        const int sw = weight + t * kWarps, sx = activation + t * kWarps;
        const int col      = quad * Bf16Decoder::kRun;
        const bool present = group < parallel && sw < steps;
        const uint4 w      = present ? Bf16Decoder::load(a, a.row_begin, sw * kStep + col).words
                                     : make_uint4(0, 0, 0, 0);
        const uint4 v =
            token < a.tokens && sx < steps
                ? load_vec<uint4>(x + static_cast<std::int64_t>(token) * a.ldx + sx * kStep + col)
                : make_uint4(0, 0, 0, 0);
        // All lanes issue both instructions, including an incomplete final
        // turn. A split with no turn must retain its prior sum bit for bit.
        const float prev0 = c0, prev1 = c1;
        mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
        mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
        if (!present) {
            c0 = prev0;
            c1 = prev1;
        }
    }
    // Only the matching weight and activation splits have the original dot.
    // first can be negative for a column to the left of the diagonal.
    const int first = quad * 2 - group * Pitch;
    if (first >= 0 && first < Pitch) partial[weight][first] = c0;
    if (first + 1 >= 0 && first + 1 < Pitch) partial[weight][first + 1] = c1;
    __syncthreads();
    const int out = threadIdx.x;
    if (out >= a.tokens) return;
    float sum = partial[0][out];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) sum += partial[w][out];
    store_output<Epilogue::Store>(a, 0, out, sum);
}
// An MMA column group and its matching A row are an independent split.
// Only the diagonal blocks contribute to the output.
// For one, two or four columns per split, one warp handles eight,
// four or two of the original sixteen splits, respectively.
template <int Pitch>
__global__ void skip_turns(generic::GemmArgs a) {
    constexpr int parallel = 8 / Pitch;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, quad = lane % 4;
    const int weight     = warp * parallel + group;
    const int token      = group % Pitch;
    const int activation = warp * parallel + group / Pitch;
    const int steps      = a.k / kStep;
    const auto* x        = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float partial[kWarps][Pitch];
    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
    for (int t = 0; t < kTurns; ++t) {
        if (warp * parallel + t * kWarps >= steps) break;
        const int sw = weight + t * kWarps, sx = activation + t * kWarps;
        const int col      = quad * Bf16Decoder::kRun;
        const bool present = group < parallel && sw < steps;
        const uint4 w      = present ? Bf16Decoder::load(a, a.row_begin, sw * kStep + col).words
                                     : make_uint4(0, 0, 0, 0);
        const uint4 v =
            token < a.tokens && sx < steps
                ? load_vec<uint4>(x + static_cast<std::int64_t>(token) * a.ldx + sx * kStep + col)
                : make_uint4(0, 0, 0, 0);
        // All lanes issue both instructions, including an incomplete final
        // turn. A split with no turn must retain its prior sum bit for bit.
        const float prev0 = c0, prev1 = c1;
        mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
        mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
        if (!present) {
            c0 = prev0;
            c1 = prev1;
        }
    }
    // Only the matching weight and activation splits have the original dot.
    // first can be negative for a column to the left of the diagonal.
    const int first = quad * 2 - group * Pitch;
    if (first >= 0 && first < Pitch) partial[weight][first] = c0;
    if (first + 1 >= 0 && first + 1 < Pitch) partial[weight][first + 1] = c1;
    __syncthreads();
    const int out = threadIdx.x;
    if (out >= a.tokens) return;
    float sum = partial[0][out];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) sum += partial[w][out];
    store_output<Epilogue::Store>(a, 0, out, sum);
}

// An MMA column group and its matching A row are an independent split.
// Only the diagonal blocks contribute to the output.
// For one, two or four columns per split, one warp handles eight,
// four or two of the original sixteen splits, respectively.
template <int Pitch>
__global__ void loop_turns(generic::GemmArgs a) {
    constexpr int parallel = 8 / Pitch;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, quad = lane % 4;
    const int weight     = warp * parallel + group;
    const int token      = group % Pitch;
    const int activation = warp * parallel + group / Pitch;
    const int steps      = a.k / kStep;
    const auto* x        = static_cast<const __nv_bfloat16*>(a.x);
    __shared__ float partial[kWarps][Pitch];
    pdl::wait_for_dependencies();
    if (a.pdl_prefetch && threadIdx.x == 0) pdl::trigger_dependents();
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll 1
    for (int t = 0; t < kTurns; ++t) {
        if (warp * parallel + t * kWarps >= steps) break;
        const int sw = weight + t * kWarps, sx = activation + t * kWarps;
        const int col      = quad * Bf16Decoder::kRun;
        const bool present = group < parallel && sw < steps;
        const uint4 w      = present ? Bf16Decoder::load(a, a.row_begin, sw * kStep + col).words
                                     : make_uint4(0, 0, 0, 0);
        const uint4 v =
            token < a.tokens && sx < steps
                ? load_vec<uint4>(x + static_cast<std::int64_t>(token) * a.ldx + sx * kStep + col)
                : make_uint4(0, 0, 0, 0);
        // All lanes issue both instructions, including an incomplete final
        // turn. A split with no turn must retain its prior sum bit for bit.
        const float prev0 = c0, prev1 = c1;
        mma_bf16(c0, c1, c2, c3, w.x, 0, w.y, 0, v.x, v.y);
        mma_bf16(c0, c1, c2, c3, w.z, 0, w.w, 0, v.z, v.w);
        if (!present) {
            c0 = prev0;
            c1 = prev1;
        }
    }
    // Only the matching weight and activation splits have the original dot.
    // first can be negative for a column to the left of the diagonal.
    const int first = quad * 2 - group * Pitch;
    if (first >= 0 && first < Pitch) partial[weight][first] = c0;
    if (first + 1 >= 0 && first + 1 < Pitch) partial[weight][first + 1] = c1;
    __syncthreads();
    const int out = threadIdx.x;
    if (out >= a.tokens) return;
    float sum = partial[0][out];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) sum += partial[w][out];
    store_output<Epilogue::Store>(a, 0, out, sum);
}
#endif


} }
