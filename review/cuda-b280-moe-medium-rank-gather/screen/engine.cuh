#include "core/per_device.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/arch_limits.h"
#include "ops/moe/moe_internal.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops::detail::moe {
namespace {

// A combine CTA covers 64 runs of eight features of one token: a token of 2048..2816 features
// spreads over four to six CTAs instead of one.
constexpr int kCombineThreads = 64;
// Experts whose runs a thread has in flight before it sums them.
constexpr int kCombineBatch = 8;

// Grid (token, run of 64 * 8 features); each thread owns one run of eight features. It issues
// the loads of up to kCombineBatch experts' runs before it sums them, in k order: the sums of the
// loop that loaded one run at a time, the same bytes (one CTA per token with a load per k waited
// on L2 eight times; Qwen3.6-35B 1.86 -> 1.40 us, Nemotron 2.48 -> 1.36 us, Gemma 4 26B 2.31 ->
// 1.22 us in a graph, RTX 5090).
template <int FixedK>
__global__ __launch_bounds__(kCombineThreads) void combine_kernel(CombineArgs a) {
    const int top_k = FixedK != 0 ? FixedK : a.top_k;
    // CombineArgs::pdl: y comes from the down stage.
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int t = static_cast<int>(blockIdx.x);
    const int h =
        (static_cast<int>(blockIdx.y) * kCombineThreads + static_cast<int>(threadIdx.x)) * 8;
    if (h >= a.hidden) return;
    const auto* y    = static_cast<const __nv_bfloat16*>(a.y);
    auto* out        = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(t) * a.hidden;
    const int* slots     = a.slot_of + static_cast<std::int64_t>(t) * top_k;
    const float* weights = a.weights + static_cast<std::int64_t>(t) * top_k;
    uint4 shared{};
    uint4 residual{};
    if (a.shared != nullptr) {
        shared = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(a.shared) +
                                                 static_cast<std::int64_t>(t) * a.hidden + h);
    }
    if (a.add_residual) residual = *reinterpret_cast<const uint4*>(out + h);
    float gate = 1.0F;
    if (a.shared_gate != nullptr) {
        const float l = __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]);
        gate          = 1.0F / (1.0F + expf(-l));
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < top_k; k0 += kCombineBatch) {
        uint4 raw[kCombineBatch];
        float w[kCombineBatch];
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                w[i]   = weights[k0 + i];
                raw[i] = *reinterpret_cast<const uint4*>(
                    y + static_cast<std::int64_t>(slots[k0 + i]) * a.hidden + h);
            }
        }
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                const auto* v = reinterpret_cast<const __nv_bfloat162*>(&raw[i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(v[j]);
                    acc[2 * j]     = fmaf(w[i], f.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(w[i], f.y, acc[2 * j + 1]);
                }
            }
        }
    }
    if (a.shared != nullptr) {
        const auto* v = reinterpret_cast<const __nv_bfloat162*>(&shared);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(v[j]);
            acc[2 * j]     = fmaf(gate, f.x, acc[2 * j]);
            acc[2 * j + 1] = fmaf(gate, f.y, acc[2 * j + 1]);
        }
    }
    if (a.add_residual) {
        const auto* r = reinterpret_cast<const __nv_bfloat162*>(&residual);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(r[j]);
            acc[2 * j] += f.x;
            acc[2 * j + 1] += f.y;
        }
    }
    uint4 packed;
    auto* o = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    *reinterpret_cast<uint4*>(out + h) = packed;
}

// The slot map permutes all T*K physical expert rows. At T1 each lane stages
// its own column and may exit on a partial strip. At T2-4 each warp stages K
// independent rows for the CTA, then reads any of the T*K rows for one token
// in rank order. Only full 64-feature strips take this exchange.
template <int K, bool Multi>
__global__ __launch_bounds__(Multi ? 128
                                   : kCombineThreads) void combine_strip_kernel(CombineArgs a) {
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int stride = Multi ? 32 : kCombineThreads;
    const int thread     = static_cast<int>(threadIdx.x);
    const int tid        = Multi ? thread % stride : thread;
    const int token      = Multi ? thread / stride : 0;
    const int h          = (static_cast<int>(blockIdx.x) * stride + tid) * 2;
    if constexpr (!Multi) {
        if (h >= a.hidden) return;
    }
    const int offset = token * a.hidden + h;
    const auto* y    = static_cast<const __nv_bfloat16*>(a.y);
    auto* out        = static_cast<__nv_bfloat16*>(a.out) + offset;
    __nv_bfloat162 shared{}, residual{};
    if (a.shared != nullptr) {
        const auto* x = static_cast<const __nv_bfloat16*>(a.shared) + offset;
        shared        = *reinterpret_cast<const __nv_bfloat162*>(x);
    }
    if (a.add_residual) residual = *reinterpret_cast<const __nv_bfloat162*>(out);
    const float logit =
        a.shared_gate != nullptr
            ? __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[token])
            : 0.0F;
    int slot[K];
    float weight[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        slot[i]   = a.slot_of[token * K + i];
        weight[i] = a.weights[token * K + i];
    }
    extern __shared__ __nv_bfloat162 pairs[];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        pairs[stride * (token * K + i) + tid] =
            *reinterpret_cast<const __nv_bfloat162*>(y + (token * K + i) * a.hidden + h);
    }
    const float gate = a.shared_gate != nullptr ? 1.0F / (1.0F + expf(-logit)) : 1.0F;
    if constexpr (Multi) __syncthreads();
    float lo = 0.0F, hi = 0.0F;
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const auto v = __bfloat1622float2(pairs[stride * slot[i] + tid]);
        lo           = fmaf(weight[i], v.x, lo);
        hi           = fmaf(weight[i], v.y, hi);
    }
    if (a.shared != nullptr) {
        const auto v = __bfloat1622float2(shared);
        lo           = fmaf(gate, v.x, lo);
        hi           = fmaf(gate, v.y, hi);
    }
    if (a.add_residual) {
        const auto v = __bfloat1622float2(residual);
        lo += v.x;
        hi += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(lo, hi);
}

template <bool Multi>
void launch_combine_strip(const CombineArgs& args, cudaStream_t stream) {
    static const auto kernels =
        std::array{combine_strip_kernel<9, Multi>,  combine_strip_kernel<10, Multi>,
                   combine_strip_kernel<11, Multi>, combine_strip_kernel<12, Multi>,
                   combine_strip_kernel<13, Multi>, combine_strip_kernel<14, Multi>,
                   combine_strip_kernel<15, Multi>, combine_strip_kernel<16, Multi>};
    const auto kernel      = kernels[args.top_k - 9];
    constexpr int stride   = Multi ? 32 : kCombineThreads;
    const unsigned threads = Multi ? 32 * args.tokens : kCombineThreads;
    const unsigned blocks  = (args.hidden / 2 + stride - 1) / stride;
    const std::size_t smem = sizeof(__nv_bfloat162) * threads * args.top_k;
    if (args.pdl != 0) {
        CUDA_CHECK(
            pdl::launch_dependent({dim3(blocks), dim3(threads), smem, stream}, kernel, args));
        return;
    }
    kernel<<<blocks, threads, smem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
void launch_combine_k(const CombineArgs& args, cudaStream_t stream) {
    if constexpr (K == 0) {
        if (args.top_k > 8 && args.top_k <= 16) {
            // Bound every physical row address.
            constexpr int limit = std::numeric_limits<int>::max() / 16;
            if (args.tokens == 1 && args.hidden <= limit) {
                return launch_combine_strip<false>(args, stream);
            }
            // On longer strips a direct gather can hide the slot read. Limit
            // the exchange to 64 KiB of expert outputs per token, including
            // the boundary. This also keeps T*K*H within signed int.
            constexpr int max_pairs = 64 * 1024 / sizeof(__nv_bfloat162);
            const auto pairs        = static_cast<std::int64_t>(args.hidden / 2) * args.top_k;
            if (args.tokens >= 2 && args.tokens <= 4 && args.hidden % 64 == 0 &&
                pairs <= max_pairs) {
                return launch_combine_strip<true>(args, stream);
            }
        }
    }
    const dim3 grid(
        static_cast<unsigned>(args.tokens),
        static_cast<unsigned>((args.hidden / 8 + kCombineThreads - 1) / kCombineThreads));
    if (args.pdl != 0) {
        CUDA_CHECK(pdl::launch_dependent({grid, dim3(kCombineThreads), 0, stream},
                                         combine_kernel<K>, args));
        return;
    }
    combine_kernel<K><<<grid, kCombineThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

// Read the slot map up front and expose all expert packets before
// consuming the first rank. Each thread owns consecutive BF16 pairs.
template <int K>
__global__ __launch_bounds__(kCombineThreads) void combine_window_kernel(CombineArgs a) {
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int Pairs = 2, width = Pairs * 2;
    using Packet = uint2;
    const int t  = blockIdx.y;
    const int h  = (static_cast<int>(blockIdx.x) * kCombineThreads + threadIdx.x) * width;
    if (h >= a.hidden) return;
    const auto offset = static_cast<std::int64_t>(t) * a.hidden + h;
    const auto base   = static_cast<std::int64_t>(t) * K;
    int slot[K];
    float weight[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        slot[i]   = a.slot_of[base + i];
        weight[i] = a.weights[base + i];
    }
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    auto* out     = static_cast<__nv_bfloat16*>(a.out) + offset;
    Packet shared{}, residual{};
    if (a.shared)
        shared =
            *reinterpret_cast<const Packet*>(static_cast<const __nv_bfloat16*>(a.shared) + offset);
    if (a.add_residual) residual = *reinterpret_cast<const Packet*>(out);
    const float logit =
        a.shared_gate ? __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]) : 0.f;
    Packet raw[K];
#pragma unroll
    for (int i = 0; i < K; ++i)
        raw[i] =
            *reinterpret_cast<const Packet*>(y + static_cast<std::int64_t>(slot[i]) * a.hidden + h);
    const float gate  = a.shared_gate ? 1.f / (1.f + expf(-logit)) : 1.f;
    float2 sum[Pairs] = {};
    const auto read   = [](const Packet& p, int j) {
        return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&p)[j]);
    };
#pragma unroll
    for (int i = 0; i < K; ++i) {
#pragma unroll
        for (int j = 0; j < Pairs; ++j) {
            const auto v = read(raw[i], j);
            sum[j].x     = fmaf(weight[i], v.x, sum[j].x);
            sum[j].y     = fmaf(weight[i], v.y, sum[j].y);
        }
    }
    Packet result;
#pragma unroll
    for (int j = 0; j < Pairs; ++j) {
        if (a.shared) {
            const auto v = read(shared, j);
            sum[j].x     = fmaf(gate, v.x, sum[j].x);
            sum[j].y     = fmaf(gate, v.y, sum[j].y);
        }
        if (a.add_residual) {
            const auto v = read(residual, j);
            sum[j].x += v.x;
            sum[j].y += v.y;
        }
        reinterpret_cast<__nv_bfloat162*>(&result)[j] = __floats2bfloat162_rn(sum[j].x, sum[j].y);
    }
    *reinterpret_cast<Packet*>(out) = result;
}

// At full fan-in the wide gather holds 8 x 16 bytes of Y per thread.
// On small grids, give each lane just one pair. This cuts the live Y to
// 32 bytes and exposes up to four times as many CTAs. Visit adjacent runs
// of one token together and ask for its metadata before optional inputs.
__global__ void combine_pairs_kernel(CombineArgs a) {
    // CombineArgs::pdl: y comes from the down stage.
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int t = static_cast<int>(blockIdx.y);
    const int h =
        (static_cast<int>(blockIdx.x) * kCombineThreads + static_cast<int>(threadIdx.x)) * 2;
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    int slot[kCombineBatch];
    float weight[kCombineBatch];
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        slot[i]   = a.slot_of[t * kCombineBatch + i];
        weight[i] = a.weights[t * kCombineBatch + i];
    }
    if (h >= a.hidden) return;
    const auto offset = static_cast<std::int64_t>(t) * a.hidden + h;
    auto* out = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(a.out) + offset);
    __nv_bfloat162 shared{}, residual{};
    if (a.shared != nullptr) {
        shared = *reinterpret_cast<const __nv_bfloat162*>(
            static_cast<const __nv_bfloat16*>(a.shared) + offset);
    }
    if (a.add_residual) residual = *out;
    float gate = 1.0F;
    if (a.shared_gate != nullptr) {
        const float l = __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]);
        gate          = 1.0F / (1.0F + expf(-l));
    }
    __nv_bfloat162 raw[kCombineBatch];
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        raw[i] = *reinterpret_cast<const __nv_bfloat162*>(
            y + static_cast<std::int64_t>(slot[i]) * a.hidden + h);
    }
    float2 sum{};
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        const auto v = __bfloat1622float2(raw[i]);
        sum.x        = fmaf(weight[i], v.x, sum.x);
        sum.y        = fmaf(weight[i], v.y, sum.y);
    }
    if (a.shared != nullptr) {
        const auto v = __bfloat1622float2(shared);
        sum.x        = fmaf(gate, v.x, sum.x);
        sum.y        = fmaf(gate, v.y, sum.y);
    }
    if (a.add_residual) {
        const auto v = __bfloat1622float2(residual);
        sum.x += v.x;
        sum.y += v.y;
    }
    *out = __floats2bfloat162_rn(sum.x, sum.y);
}

} // namespace

void launch_combine(const CombineArgs& args, cudaStream_t stream) {
    // Once the original grid exposes enough parallelism, its wider loads
    // are cheaper than four sets of metadata loads. See proposal AY.
    constexpr int max_wide_ctas = 96;
    const int wide_runs         = (args.hidden / 8 + kCombineThreads - 1) / kCombineThreads;
    if (args.top_k == kCombineBatch &&
        static_cast<std::int64_t>(args.tokens) * wide_runs <= max_wide_ctas) {
        const dim3 grid(
            static_cast<unsigned>((args.hidden / 2 + kCombineThreads - 1) / kCombineThreads),
            static_cast<unsigned>(args.tokens));
        if (args.pdl != 0) {
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(kCombineThreads), 0, stream},
                                             combine_pairs_kernel, args));
        } else {
            combine_pairs_kernel<<<grid, kCombineThreads, 0, stream>>>(args);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    // Keep the short physical-order exchanges above eight ranks. In
    // the same small-grid regime as the paired gather, expose all ranks
    // at once and give a lane two pairs.
    if (args.top_k >= 1 && args.top_k <= 16 && args.top_k != 8 &&
        (args.top_k < 8 || args.tokens > 4) && args.hidden % 8 == 0 &&
        static_cast<std::int64_t>(args.tokens) * wide_runs <= max_wide_ctas) {
        static const auto window = std::array{
            combine_window_kernel<1>,  combine_window_kernel<2>,  combine_window_kernel<3>,
            combine_window_kernel<4>,  combine_window_kernel<5>,  combine_window_kernel<6>,
            combine_window_kernel<7>,  combine_window_kernel<8>,  combine_window_kernel<9>,
            combine_window_kernel<10>, combine_window_kernel<11>, combine_window_kernel<12>,
            combine_window_kernel<13>, combine_window_kernel<14>, combine_window_kernel<15>,
            combine_window_kernel<16>};
        const dim3 grid((args.hidden / 4 + kCombineThreads - 1) / kCombineThreads, args.tokens);
        CUDA_CHECK(pdl::launch({grid, dim3(kCombineThreads), 0, stream}, args.pdl != 0, false,
                               window[args.top_k - 1], args));
        return;
    }
    switch (args.top_k) {
    case 2:
        return launch_combine_k<2>(args, stream);
    case 4:
        return launch_combine_k<4>(args, stream);
    default:
        return launch_combine_k<0>(args, stream);
    }
}

} // namespace ninferno::ops::detail::moe

namespace ninferno::ops::detail::moe {
template <int FixedK>
__global__ __launch_bounds__(kCombineThreads) void contiguous_kernel(CombineArgs a) {
    const int top_k = FixedK != 0 ? FixedK : a.top_k;
    // CombineArgs::pdl: y comes from the down stage.
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int t = static_cast<int>(blockIdx.y);
    const int h =
        (static_cast<int>(blockIdx.x) * kCombineThreads + static_cast<int>(threadIdx.x)) * 8;
    if (h >= a.hidden) return;
    const auto* y    = static_cast<const __nv_bfloat16*>(a.y);
    auto* out        = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(t) * a.hidden;
    const int* slots     = a.slot_of + static_cast<std::int64_t>(t) * top_k;
    const float* weights = a.weights + static_cast<std::int64_t>(t) * top_k;
    uint4 shared{};
    uint4 residual{};
    if (a.shared != nullptr) {
        shared = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(a.shared) +
                                                 static_cast<std::int64_t>(t) * a.hidden + h);
    }
    if (a.add_residual) residual = *reinterpret_cast<const uint4*>(out + h);
    float gate = 1.0F;
    if (a.shared_gate != nullptr) {
        const float l = __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]);
        gate          = 1.0F / (1.0F + expf(-l));
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < top_k; k0 += kCombineBatch) {
        uint4 raw[kCombineBatch];
        float w[kCombineBatch];
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                w[i]   = weights[k0 + i];
                raw[i] = *reinterpret_cast<const uint4*>(
                    y + static_cast<std::int64_t>(slots[k0 + i]) * a.hidden + h);
            }
        }
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                const auto* v = reinterpret_cast<const __nv_bfloat162*>(&raw[i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(v[j]);
                    acc[2 * j]     = fmaf(w[i], f.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(w[i], f.y, acc[2 * j + 1]);
                }
            }
        }
    }
    if (a.shared != nullptr) {
        const auto* v = reinterpret_cast<const __nv_bfloat162*>(&shared);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(v[j]);
            acc[2 * j]     = fmaf(gate, f.x, acc[2 * j]);
            acc[2 * j + 1] = fmaf(gate, f.y, acc[2 * j + 1]);
        }
    }
    if (a.add_residual) {
        const auto* r = reinterpret_cast<const __nv_bfloat162*>(&residual);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(r[j]);
            acc[2 * j] += f.x;
            acc[2 * j + 1] += f.y;
        }
    }
    uint4 packed;
    auto* o = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    *reinterpret_cast<uint4*>(out + h) = packed;
}


}
