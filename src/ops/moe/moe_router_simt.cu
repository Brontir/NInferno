// The generic MoE's router at decode and verify widths (T = 1..8): a BF16 router of E rows
// read by one warp per row, x staged in shared memory (or read from global memory past it), FP32
// dot products. The register-MMA router takes 16 rows per CTA: 16 CTAs for 256 experts (8 for 128)
// on 170 SMs, each streaming 64 KB alone, 4.1 us per layer in the Qwen3.6-35B decode census.
// Here E / 4 CTAs of four warps share the read. A row's sum runs lane by lane over K in steps of
// 256 values and closes with one butterfly: the order depends on K alone, so a token's logits are
// the same at every T (decode and speculative verify agree), not those of the MMA router; the
// invariant profile keeps that one.
//
// Route (moe.cpp route_in_router, up to four tokens): the CTA that finishes last (a ticket) then
// selects every token's experts and plans the slots (moe_route_short.cuh) on the logits the grid
// just wrote: one launch and one dependent round trip fewer per MoE layer. A routing router
// triggers no dependents: the expert kernel starts when the grid has exited.
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/arch_limits.h"
#include "ops/moe/moe_internal.h"
#include "ops/moe/moe_route.cuh"
#include "ops/moe/moe_route_short.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail::moe {
namespace {

// Steps of 256 values (32 lanes x 8) whose loads a warp has in flight at once: a whole row of
// up to 3072 values.
constexpr int kSimtSteps = 12;

// Route: 0, or the experts a lane of the last CTA's selection (route_short's C).
// The route ticket (`ticket`, Route only) is one int of the arena's ticket page (zero since the
// page was made, #889) or of the call's workspace (zeroed by the call in stream order), zero when
// the grid starts; the last CTA sets it back. Not a device global (#882): two engines' routers in
// flight on one GPU each count on their own.
template <int T, int Route, bool Staged>
__global__ __launch_bounds__(kRouterSimtWarps *
                             32) void router_simt_kernel(GemmArgs a, SelectArgs s, PlanArgs p,
                                                         int* ticket) {
    extern __shared__ __align__(16) unsigned char router_smem[];
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int k              = a.w.k;
    const int row            = static_cast<int>(blockIdx.x) * kRouterSimtWarps + warp;
    const bool live          = row < a.rows;
    const std::uint8_t* wrow = a.w.codes + static_cast<std::int64_t>(live ? row : 0) * k * 2;
    // The weights do not come from the previous kernel: the first steps' loads go out before the
    // programmatic wait, x and every store after it.
    uint4 wv[kSimtSteps];
#pragma unroll
    for (int st = 0; st < kSimtSteps; ++st) {
        const int kk = st * 256 + lane * 8;
        wv[st]       = live && kk < k ? __ldcs(reinterpret_cast<const uint4*>(wrow + kk * 2))
                                      : make_uint4(0, 0, 0, 0);
    }
    pdl::wait_for_dependencies();
    // Routing, the next launch is the expert kernel, which waits for the route: no trigger, so it
    // launches as the last CTA exits after the plan. Triggered early, its CTAs sat resident on the
    // SMs through the router and the shared expert's kernels on the branch stream waited behind
    // them (RTX 5090, Qwen3.6-35B C=4: the layer 80.5 -> 87.3 us; #617 K).
    if (Route == 0 && threadIdx.x == 0) pdl::trigger_dependents();
    if (a.xq != nullptr) {
        const std::int64_t tasks  = static_cast<std::int64_t>(a.tokens) * (a.xq_ld / 32);
        const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * kRouterSimtWarps * 32;
        for (std::int64_t task =
                 static_cast<std::int64_t>(blockIdx.x) * kRouterSimtWarps * 32 + threadIdx.x;
             task < tasks; task += stride) {
            quantize_x_task(static_cast<const __nv_bfloat16*>(a.xq), a.xq_ldx, a.xq_k, a.xq_ld,
                            task, a.xq_codes, a.xq_scales, a.xq_sums, a.xq_lanes, a.xq_group);
        }
    }
    // Staged: x in shared memory; otherwise (T x K past the default shared memory) each warp reads
    // it from global memory, the same values in the same order.
    auto* xs      = reinterpret_cast<__nv_bfloat16*>(router_smem);
    const auto* x = static_cast<const __nv_bfloat16*>(a.x);
    if constexpr (Staged) {
        for (int i = static_cast<int>(threadIdx.x) * 8; i < T * k;
             i += kRouterSimtWarps * 32 * 8) {
            const int t = i / k;
            *reinterpret_cast<uint4*>(xs + i) = *reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(t) * a.ldx + (i - t * k));
        }
        __syncthreads();
    }
    const __nv_bfloat16* xr = Staged ? xs : x;
    const std::int64_t xld  = Staged ? k : a.ldx;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0F;
    for (int base = 0; base < k; base += kSimtSteps * 256) {
        if (base > 0) {
#pragma unroll
            for (int st = 0; st < kSimtSteps; ++st) {
                const int kk = base + st * 256 + lane * 8;
                wv[st] = live && kk < k ? __ldcs(reinterpret_cast<const uint4*>(wrow + kk * 2))
                                        : make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int st = 0; st < kSimtSteps; ++st) {
            const int kk = base + st * 256 + lane * 8;
            if (kk >= k) break;
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv[st]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xr + t * xld + kk);
                const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(wp[j]);
                    const float2 xf = __bfloat1622float2(xp[j]);
                    acc[t]          = fmaf(wf.x, xf.x, acc[t]);
                    acc[t]          = fmaf(wf.y, xf.y, acc[t]);
                }
            }
        }
    }
    // One butterfly step for all tokens at once: their shuffles wait together.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float other[T];
#pragma unroll
        for (int t = 0; t < T; ++t) other[t] = __shfl_xor_sync(0xffffffffU, acc[t], o);
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += other[t];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (lane == 0 && live) {
            float bias = 0.0F;
            if (a.bias != nullptr) {
                bias = a.bias_bf16
                           ? __bfloat162float(static_cast<const __nv_bfloat16*>(a.bias)[row])
                           : static_cast<const float*>(a.bias)[row];
            }
            a.out_f32[static_cast<std::int64_t>(t) * a.rows + row] = acc[t] + bias;
        }
    }
    if constexpr (Route != 0) {
        // Every CTA's logits out before its ticket; the last one reads them all. Each warp's lane
        // 0 stores its rows: every thread's fence, then the barrier, before thread 0 counts the
        // CTA in (without it a CTA counted itself in while its other warps were still summing,
        // and the last CTA routed on the logits buffer's previous bytes).
        __threadfence();
        __syncthreads();
        bool last = false;
        if (threadIdx.x == 0) {
            last = atomicAdd(ticket, 1) == static_cast<int>(gridDim.x) - 1;
            if (last) *ticket = 0;
        }
        if (!__syncthreads_or(last)) return;
        __threadfence();
        // x's staging is done (the barrier), so its shared memory is the route's.
        route_short<Route, 1>(s, p, warp, lane, router_smem);
    }
}

template <int T, int Route, bool Staged>
void launch_route(const GemmArgs& args, const SelectArgs& select, const PlanArgs& plan, int* ticket,
                  cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((args.rows + kRouterSimtWarps - 1) / kRouterSimtWarps));
    std::size_t smem = Staged ? router_simt_smem_bytes(T, args.w.k) : 0;
    if constexpr (Route != 0) smem = std::max(smem, route_short_smem_bytes<Route, 1>(T));
    const auto kernel = router_simt_kernel<T, Route, Staged>;
    // Urgent: a decode layer's shared expert runs beside it on the branch stream (moe.cpp
    // shared_branch), and its pending CTAs otherwise go first.
    CUDA_CHECK(pdl::launch({grid, dim3(kRouterSimtWarps * 32), smem, stream}, args.pdl != 0, true,
                           kernel, args, select, plan, ticket));
}

template <int T>
void launch_t(const GemmArgs& args, const SelectArgs* select, const PlanArgs* plan, int* ticket,
              cudaStream_t stream) {
    const bool staged = router_simt_smem_bytes(T, args.w.k) <= kStaticSharedBytesPerBlock;
    const auto launch = [&]<int Route>() {
        const SelectArgs s = select != nullptr ? *select : SelectArgs{};
        const PlanArgs p   = plan != nullptr ? *plan : PlanArgs{};
        if (staged) {
            launch_route<T, Route, true>(args, s, p, ticket, stream);
        } else {
            launch_route<T, Route, false>(args, s, p, ticket, stream);
        }
    };
    if constexpr (T <= kRouterSimtWarps) {
        if (select != nullptr) {
            if (select->experts <= 128) {
                launch.template operator()<4>();
            } else {
                launch.template operator()<8>();
            }
            return;
        }
    }
    launch.template operator()<0>();
}

// The caller already supplied every logit after its rounding boundary.
// Only the expert activation (a.xq, not a.x) needs R8 packing.
template <bool Quantize>
__global__ void projected_router_kernel(GemmArgs a) {
    pdl::wait_for_dependencies();
    const auto* logits        = static_cast<const __nv_bfloat16*>(a.x);
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t n      = static_cast<std::int64_t>(a.tokens) * a.rows;
    for (std::int64_t i = start; i < n; i += stride) { a.out_f32[i] = __bfloat162float(logits[i]); }
    if constexpr (Quantize) {
        const std::int64_t tasks = static_cast<std::int64_t>(a.tokens) * (a.xq_ld / 32);
        for (std::int64_t i = start; i < tasks; i += stride) {
            quantize_x_task(static_cast<const __nv_bfloat16*>(a.xq), a.xq_ldx, a.xq_k, a.xq_ld, i,
                            a.xq_codes, a.xq_scales, a.xq_sums, a.xq_lanes, a.xq_group);
        }
    }
}

} // namespace

void launch_projected_router(const GemmArgs& args, cudaStream_t stream) {
    constexpr int threads = 128;
    const auto rows       = std::max(args.rows, args.xq_ld / 32);
    const auto work       = static_cast<std::int64_t>(args.tokens) * rows;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((work + threads - 1) / threads, 4096));
    const auto kernel =
        args.xq != nullptr ? projected_router_kernel<true> : projected_router_kernel<false>;
    CUDA_CHECK(
        pdl::launch({dim3(blocks), dim3(threads), 0, stream}, args.pdl != 0, true, kernel, args));
}

void launch_router_simt(const GemmArgs& args, cudaStream_t stream, const SelectArgs* select,
                        const PlanArgs* plan, int* route_ticket) {
    if (select != nullptr && (plan == nullptr || select->tokens > kRouterSimtWarps ||
                              !short_route(select->experts, select->top_k))) {
        throw std::invalid_argument(
            "moe: the router routes at most four tokens, 256 experts and top-k 8");
    }
    if (select != nullptr && route_ticket == nullptr) {
        throw std::invalid_argument("moe: a routing router counts on the call's route ticket");
    }
    switch (args.tokens) {
    case 1:
        launch_t<1>(args, select, plan, route_ticket, stream);
        return;
    case 2:
        launch_t<2>(args, select, plan, route_ticket, stream);
        return;
    case 3:
        launch_t<3>(args, select, plan, route_ticket, stream);
        return;
    case 4:
        launch_t<4>(args, select, plan, route_ticket, stream);
        return;
    case 5:
        launch_t<5>(args, select, plan, route_ticket, stream);
        return;
    case 6:
        launch_t<6>(args, select, plan, route_ticket, stream);
        return;
    case 7:
        launch_t<7>(args, select, plan, route_ticket, stream);
        return;
    case 8:
        launch_t<8>(args, select, plan, route_ticket, stream);
        return;
    default:
        throw std::invalid_argument("moe: the SIMT router takes 1..8 tokens");
    }
}

} // namespace ninferno::ops::detail::moe
