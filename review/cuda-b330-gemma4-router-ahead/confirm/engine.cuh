// Prefill route of the Gemma 4 sparse MoE: a tensor-core router, grouping of
// the assignments by expert, grouped gate/up and down GEMMs over the packed
// columns, and a rank-ordered reduction. The grouped GEMMs come in two tiers:
// A4 (activations encoded to NVFP4, block-scaled e2m1 MMA) and A16 (BF16
// activations against weights decoded to BF16, which is exact for NVFP4).

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include "ops/gemma4_moe/gemma4_moe_common.cuh"
#include "ops/gemma4_moe/gemma4_moe_internal.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::gemma4 {
namespace {

// ---- router -------------------------------------------------------------------------------------
// logits[t, e] = (R[e] . (x_t * scale)) * 2816^-0.5 / rms(x_t). The product
// x*scale is split into a BF16 head and a BF16 tail and both go through the
// MMA, so the logit carries about sixteen significant bits of the product
// rather than eight: selection then agrees with the FP32 router of the smaller
// routes except at genuine near-ties.
constexpr int kRouterBM      = kRouterTileTokens;  // tokens per block
constexpr int kRouterBN      = kRouterTileExperts; // experts per block
constexpr int kRouterBK      = 64;
constexpr int kRouterWarps   = 4; // each warp: 16 tokens x 16 experts
constexpr int kRouterThreads = kRouterWarps * 32;
static_assert(kRouterKTiles * kRouterBK == kHidden);

// blockIdx.z is a slice of K: the block writes its partial dot products and,
// from the first expert tile, its partial sums of squares; the consumer adds
// the slices (RouterPartials).
__global__ __launch_bounds__(kRouterThreads) void stock_router(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ router,
    const float* __restrict__ router_scale, float* __restrict__ dot_out,
    float* __restrict__ square_out, int tokens) {
    __shared__ __align__(16) __nv_bfloat16 weight_tile[2][kRouterBN * kRouterBK];
    __shared__ __align__(16) __nv_bfloat16 head_tile[2][kRouterBM * kRouterBK];
    __shared__ __align__(16) __nv_bfloat16 tail_tile[2][kRouterBM * kRouterBK];

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    const int split   = static_cast<int>(blockIdx.z);
    const int k_count = kRouterKTiles / static_cast<int>(gridDim.z);
    const int k_first = split * k_count;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int token0  = static_cast<int>(blockIdx.x) * kRouterBM;
    const int expert0 = static_cast<int>(blockIdx.y) * kRouterBN;
    // Staging of the activation: one sixteen-byte chunk a thread.
    const int stage_token = tid >> 3;
    const int stage_chunk = tid & 7;
    const bool token_live = token0 + stage_token < tokens;
    const __nv_bfloat16* token_row =
        x + static_cast<std::int64_t>(token_live ? token0 + stage_token : 0) * kHidden;

    auto stage_weight = [&](int slot, int k_tile) {
        for (int item = tid; item < kRouterBN * (kRouterBK / 8); item += kRouterThreads) {
            const int row   = item >> 3;
            const int chunk = item & 7;
            cp_async<16, Cache::cg>(
                &weight_tile[slot][row * kRouterBK + gemm_swz64(row, chunk * 8)],
                router + static_cast<std::int64_t>(expert0 + row) * kHidden + k_tile * kRouterBK +
                    chunk * 8);
        }
        cp_commit();
    };
    float square = 0.0F;
    uint4 pending_x{};
    float4 pending_s0{}, pending_s1{};
    auto load_x = [&](int k_tile) {
        const int h = k_tile * kRouterBK + stage_chunk * 8;
        pending_x   = token_live ? load_vec<uint4>(token_row + h) : make_uint4(0, 0, 0, 0);
        pending_s0  = load_vec<float4>(router_scale + h);
        pending_s1  = load_vec<float4>(router_scale + h + 4);
    };
    auto store_x = [&](int slot) {
        float value[8];
        bf16x8_to_float(pending_x, value);
        const float scale[8]{pending_s0.x, pending_s0.y, pending_s0.z, pending_s0.w,
                             pending_s1.x, pending_s1.y, pending_s1.z, pending_s1.w};
        std::uint32_t head[4], tail[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float v0             = value[2 * pair] * scale[2 * pair];
            const float v1             = value[2 * pair + 1] * scale[2 * pair + 1];
            const __nv_bfloat162 top   = __floats2bfloat162_rn(v0, v1);
            const float2 top_f         = __bfloat1622float2(top);
            const __nv_bfloat162 below = __floats2bfloat162_rn(v0 - top_f.x, v1 - top_f.y);
            head[pair]                 = *reinterpret_cast<const std::uint32_t*>(&top);
            tail[pair]                 = *reinterpret_cast<const std::uint32_t*>(&below);
            square                     = fmaf(value[2 * pair], value[2 * pair], square);
            square                     = fmaf(value[2 * pair + 1], value[2 * pair + 1], square);
        }
        const int at = stage_token * kRouterBK + gemm_swz64(stage_token, stage_chunk * 8);
        store_vec(&head_tile[slot][at], make_uint4(head[0], head[1], head[2], head[3]));
        store_vec(&tail_tile[slot][at], make_uint4(tail[0], tail[1], tail[2], tail[3]));
    };

    stage_weight(0, k_first);
    load_x(k_first);
    store_x(0);

    float acc[2][4] = {};
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int step = 0; step < k_count; ++step) {
        const int slot = step & 1;
        cp_wait<0>();
        __syncthreads();
        const bool more = step + 1 < k_count;
        if (more) {
            stage_weight(slot ^ 1, k_first + step + 1);
            load_x(k_first + step + 1);
        }
#pragma unroll
        for (int k16 = 0; k16 < kRouterBK / 16; ++k16) {
            unsigned head[4], tail[4];
            const int col = k16 * 16 + a_col;
            ldmatrix_x4(head[0], head[1], head[2], head[3],
                        smem_addr(&head_tile[slot][a_row * kRouterBK + gemm_swz64(a_row, col)]));
            ldmatrix_x4(tail[0], tail[1], tail[2], tail[3],
                        smem_addr(&tail_tile[slot][a_row * kRouterBK + gemm_swz64(a_row, col)]));
#pragma unroll
            for (int n8 = 0; n8 < 2; ++n8) {
                const int row = warp * 16 + n8 * 8 + b_row;
                unsigned b[2];
                ldmatrix_x2(
                    b[0], b[1],
                    smem_addr(
                        &weight_tile[slot][row * kRouterBK + gemm_swz64(row, k16 * 16 + b_col)]));
                mma_bf16(acc[n8][0], acc[n8][1], acc[n8][2], acc[n8][3], head[0], head[1], head[2],
                         head[3], b[0], b[1]);
                mma_bf16(acc[n8][0], acc[n8][1], acc[n8][2], acc[n8][3], tail[0], tail[1], tail[2],
                         tail[3], b[0], b[1]);
            }
        }
        if (more) { store_x(slot ^ 1); }
    }

    square = warp_sum<8>(square);
    if (blockIdx.y == 0 && stage_chunk == 0 && token_live) {
        square_out[static_cast<std::int64_t>(split) * tokens + token0 + stage_token] = square;
    }
    const int gid = lane >> 2;
    const int lid = lane & 3;
#pragma unroll
    for (int n8 = 0; n8 < 2; ++n8) {
        const int expert = expert0 + warp * 16 + n8 * 8 + 2 * lid;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int token = token0 + gid + half * 8;
            if (token < tokens) {
                float* destination =
                    dot_out + (static_cast<std::int64_t>(split) * tokens + token) * kExperts +
                    expert;
                store_vec(destination, make_float2(acc[n8][2 * half], acc[n8][2 * half + 1]));
            }
        }
    }
}

template <bool Pipeline>
__global__ __launch_bounds__(kRouterThreads) void router_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ router,
    const float* __restrict__ router_scale, float* __restrict__ dot_out,
    float* __restrict__ square_out, int tokens) {
    constexpr int depth = Pipeline ? 4 : 2;
    __shared__ __align__(16) __nv_bfloat16 weight_tile[depth][kRouterBN * kRouterBK];
    __shared__ __align__(16) __nv_bfloat16 head_tile[2][kRouterBM * kRouterBK];
    __shared__ __align__(16) __nv_bfloat16 tail_tile[2][kRouterBM * kRouterBK];

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    const int split   = static_cast<int>(blockIdx.z);
    const int k_count = kRouterKTiles / static_cast<int>(gridDim.z);
    const int k_first = split * k_count;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int token0  = static_cast<int>(blockIdx.x) * kRouterBM;
    const int expert0 = static_cast<int>(blockIdx.y) * kRouterBN;
    // Staging of the activation: one sixteen-byte chunk a thread.
    const int stage_token = tid >> 3;
    const int stage_chunk = tid & 7;
    const bool token_live = token0 + stage_token < tokens;
    const __nv_bfloat16* token_row =
        x + static_cast<std::int64_t>(token_live ? token0 + stage_token : 0) * kHidden;

    auto stage_weight = [&](int slot, int k_tile) {
        for (int item = tid; item < kRouterBN * (kRouterBK / 8); item += kRouterThreads) {
            const int row   = item >> 3;
            const int chunk = item & 7;
            cp_async<16, Cache::cg>(
                &weight_tile[slot][row * kRouterBK + gemm_swz64(row, chunk * 8)],
                router + static_cast<std::int64_t>(expert0 + row) * kHidden + k_tile * kRouterBK +
                    chunk * 8);
        }
        cp_commit();
    };
    float square = 0.0F;

    struct Packet {
        uint4 x;
        float4 a, b;
    };

    auto load_x = [&](Packet& packet, int k_tile) {
        const int h = k_tile * kRouterBK + stage_chunk * 8;
        packet.x    = token_live ? load_vec<uint4>(token_row + h) : make_uint4(0, 0, 0, 0);
        packet.a    = load_vec<float4>(router_scale + h);
        packet.b    = load_vec<float4>(router_scale + h + 4);
    };
    auto store_x = [&](int slot, const Packet& packet) {
        const auto& [pending_x, pending_s0, pending_s1] = packet;
        float value[8];
        bf16x8_to_float(pending_x, value);
        const float scale[8]{pending_s0.x, pending_s0.y, pending_s0.z, pending_s0.w,
                             pending_s1.x, pending_s1.y, pending_s1.z, pending_s1.w};
        std::uint32_t head[4], tail[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float v0             = value[2 * pair] * scale[2 * pair];
            const float v1             = value[2 * pair + 1] * scale[2 * pair + 1];
            const __nv_bfloat162 top   = __floats2bfloat162_rn(v0, v1);
            const float2 top_f         = __bfloat1622float2(top);
            const __nv_bfloat162 below = __floats2bfloat162_rn(v0 - top_f.x, v1 - top_f.y);
            head[pair]                 = *reinterpret_cast<const std::uint32_t*>(&top);
            tail[pair]                 = *reinterpret_cast<const std::uint32_t*>(&below);
            square                     = fmaf(value[2 * pair], value[2 * pair], square);
            square                     = fmaf(value[2 * pair + 1], value[2 * pair + 1], square);
        }
        const int at = stage_token * kRouterBK + gemm_swz64(stage_token, stage_chunk * 8);
        store_vec(&head_tile[slot][at], make_uint4(head[0], head[1], head[2], head[3]));
        store_vec(&tail_tile[slot][at], make_uint4(tail[0], tail[1], tail[2], tail[3]));
    };

    float acc[2][4] = {};
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) << 3;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) << 3;

    auto product = [&](int slot, int weight) {
#pragma unroll
        for (int k16 = 0; k16 < kRouterBK / 16; ++k16) {
            unsigned head[4], tail[4];
            const int col = k16 * 16 + a_col;
            ldmatrix_x4(head[0], head[1], head[2], head[3],
                        smem_addr(&head_tile[slot][a_row * kRouterBK + gemm_swz64(a_row, col)]));
            ldmatrix_x4(tail[0], tail[1], tail[2], tail[3],
                        smem_addr(&tail_tile[slot][a_row * kRouterBK + gemm_swz64(a_row, col)]));
#pragma unroll
            for (int n8 = 0; n8 < 2; ++n8) {
                const int row = warp * 16 + n8 * 8 + b_row;
                unsigned b[2];
                ldmatrix_x2(
                    b[0], b[1],
                    smem_addr(
                        &weight_tile[weight][row * kRouterBK + gemm_swz64(row, k16 * 16 + b_col)]));
                mma_bf16(acc[n8][0], acc[n8][1], acc[n8][2], acc[n8][3], head[0], head[1], head[2],
                         head[3], b[0], b[1]);
                mma_bf16(acc[n8][0], acc[n8][1], acc[n8][2], acc[n8][3], tail[0], tail[1], tail[2],
                         tail[3], b[0], b[1]);
            }
        }
    };
    if constexpr (Pipeline) {
        constexpr int tiles = kRouterKTiles / kPrefillRouterSplits;
        Packet ahead[depth];
#pragma unroll
        for (int s = 0; s < depth - 1; ++s) {
            stage_weight(s, k_first + s);
            load_x(ahead[s], k_first + s);
        }
#pragma unroll
        for (int step = 0; step < tiles; ++step) {
            store_x(step & 1, ahead[step % depth]);
            cp_wait<depth - 2>();
            __syncthreads();
            // The previous weight slot is now dead in all warps.
            const int next = step + depth - 1;
            if (next < tiles) {
                stage_weight(next % depth, k_first + next);
                load_x(ahead[next % depth], k_first + next);
            } else
                cp_commit();
            product(step & 1, step % depth);
        }
    } else {
        Packet pending;
        stage_weight(0, k_first);
        load_x(pending, k_first);
        store_x(0, pending);
#pragma unroll 1
        for (int step = 0; step < k_count; ++step) {
            const int slot = step & 1;
            cp_wait<0>();
            __syncthreads();
            const bool more = step + 1 < k_count;
            if (more) {
                stage_weight(slot ^ 1, k_first + step + 1);
                load_x(pending, k_first + step + 1);
            }
            product(slot, slot);
            if (more) store_x(slot ^ 1, pending);
        }
    }
    square = warp_sum<8>(square);
    if (blockIdx.y == 0 && stage_chunk == 0 && token_live) {
        square_out[static_cast<std::int64_t>(split) * tokens + token0 + stage_token] = square;
    }
    const int gid = lane >> 2;
    const int lid = lane & 3;
#pragma unroll
    for (int n8 = 0; n8 < 2; ++n8) {
        const int expert = expert0 + warp * 16 + n8 * 8 + 2 * lid;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int token = token0 + gid + half * 8;
            if (token < tokens) {
                float* destination =
                    dot_out + (static_cast<std::int64_t>(split) * tokens + token) * kExperts +
                    expert;
                store_vec(destination, make_float2(acc[n8][2 * half], acc[n8][2 * half + 1]));
            }
        }
    }
}

bool router_pipeline(int tokens, int splits, int sms) {
    const int blocks = (tokens + kRouterBM - 1) / kRouterBM;
    return NINFERNO_BUILD_ARCH >= 80 && splits == kPrefillRouterSplits &&
           blocks * (kExperts / kRouterBN) * kPrefillRouterSplits <= sms;
}
}}
