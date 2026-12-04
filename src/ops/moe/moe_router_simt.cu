// The generic MoE's router at decode and verify widths (T = 1..8): a BF16 router of E rows
// read by one warp per row, x staged in shared memory (or read from global memory past it), FP32
// dot products. The register-MMA router takes 16 rows per CTA: 16 CTAs for 256 experts (8 for 128)
// on 170 SMs, each streaming 64 KB alone, 4.1 us per layer in the Qwen3.6-35B decode census.
// Here E / 4 CTAs of four warps share the read. A row's sum runs lane by lane over K in steps of
// 256 values and closes with one butterfly: the order depends on K alone, so a token's logits are
// the same at every T (decode and speculative verify agree), not those of the MMA router; the
// invariant profile keeps that one.
//
// Route (moe.cpp route_in_router): the CTA that finishes last (a ticket) then selects every token's
// experts and plans the slots, select_plan_warp_kernel's arithmetic on the logits the grid just
// wrote: one launch and one dependent round trip fewer per MoE layer. A routing router triggers no
// dependents: the expert kernel starts when the grid has exited.
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/arch_limits.h"
#include "ops/moe/moe_internal.h"
#include "ops/moe/moe_route.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ninferno::ops::detail::moe {
namespace {

// Steps of 256 values (32 lanes x 8) whose loads a warp has in flight at once: a whole row of
// up to 3072 values.
constexpr int kSimtSteps = 12;

// EXPERIMENT: phase stamps (globaltimer), NINFERNO_FRT_TIMING.
__device__ int g_frt_on                 = 0;
__device__ unsigned long long g_frt_min = ~0ULL, g_frt_wait = 0, g_frt_xs = 0, g_frt_dot = 0;
__device__ unsigned long long g_frt_acc[12];
__device__ unsigned long long g_frt_sub[4];

__device__ __forceinline__ unsigned long long frt_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// The last CTA's selection (at most four tokens of at most 256 experts, top-k <= 8): select_token's
// picks, their order, scores and weights bit for bit, with the arg-max rounds spread over the
// CTA's warps and no generic fallback in the kernel. One warp walking a token's 256 experts (sort
// eight candidates a lane, eight rounds of the warp's 64-bit maximum) after the ticket ran ~1600
// dependent instructions, and the generic selection held the kernel at 250 registers (two CTAs an
// SM: the 64 CTAs ran in two waves on a 28-SM RTX 3060): 3.4 us of the router's 7.4 in the
// Qwen3.6-35B decode on the RTX 4090, 5.3 of 14.4 on the RTX 3060 (phase stamps). Here warp t
// computes token t's scores as select_token does (the same lanes, sums and butterflies, so the
// same softmax sum) into shared memory; each of the token's Wpt warps (4 at T = 1, 2 at T = 2, 1
// from T = 3) takes the top-k of its slice of the experts, C = 8 / Wpt candidates a lane, and warp
// t takes the top-k of those Wpt x k. The order (key, then the lower id) is total, so the picks are
// select_token's.
inline constexpr int kFastExperts = kRouterRouteExperts;
inline constexpr int kFastTopK    = kRouterRouteTopK;

// The fast selection's shared bytes past the ids and job offsets (64 ints): scores, keys and expert
// scales [T][256], the warps' picks [T][Wpt * 8].
[[nodiscard]] constexpr std::size_t fast_select_smem_bytes(int tokens) {
    return static_cast<std::size_t>(tokens) * kFastExperts * 12 +
           static_cast<std::size_t>(kRouterSimtWarps) * kFastTopK * 8;
}

template <int C>
__device__ __forceinline__ void sort_desc(unsigned long long (&c)[C]) {
    const auto cas = [&](int i, int j) {
        const unsigned long long hi = c[i] > c[j] ? c[i] : c[j];
        const unsigned long long lo = c[i] > c[j] ? c[j] : c[i];
        c[i]                        = hi;
        c[j]                        = lo;
    };
    if constexpr (C == 2) {
        cas(0, 1);
    } else if constexpr (C == 4) {
        cas(0, 1);
        cas(2, 3);
        cas(0, 2);
        cas(1, 3);
        cas(1, 2);
    } else {
        // The 19-comparator network of depth 6.
        static_assert(C == 8);
        cas(0, 2), cas(1, 3), cas(4, 6), cas(5, 7);
        cas(0, 4), cas(1, 5), cas(2, 6), cas(3, 7);
        cas(0, 1), cas(2, 3), cas(4, 5), cas(6, 7);
        cas(2, 4), cas(3, 5);
        cas(1, 4), cas(3, 6);
        cas(1, 2), cas(3, 4), cas(5, 6);
    }
}

template <int T>
__device__ __forceinline__ void select_fast(const SelectArgs& a, int warp, int lane,
                                            unsigned char* smem, int* ids_shared) {
    constexpr int Wpt = T == 1 ? 4 : T == 2 ? 2 : 1; // warps a token
    constexpr int C   = kFastTopK / Wpt;             // candidates a lane: Wpt x 32 x C = 256
    static_assert(Wpt * T <= kRouterSimtWarps && Wpt * 32 * C == kFastExperts);
    auto* score_s      = reinterpret_cast<float*>(smem);
    auto* escale_s     = score_s + T * kFastExperts;
    auto* key_s        = reinterpret_cast<unsigned*>(escale_s + T * kFastExperts);
    auto* picks        = reinterpret_cast<unsigned long long*>(key_s + T * kFastExperts);
    const float NegInf = -CUDART_INF_F;
    // 1. Token `warp`'s scores and keys, select_token_lanes' arithmetic in its lane order.
    float z = 0.0F;
    if (warp < T) {
        const float* logits = a.logits + static_cast<std::int64_t>(warp) * a.experts;
        float l[8], bias[8], escale[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e   = lane + 32 * i;
            const bool in = e < a.experts;
            l[i]          = in ? logits[e] : NegInf;
            bias[i]       = in && a.selection_bias != nullptr ? a.selection_bias[e] : 0.0F;
            escale[i]     = in && a.expert_scale != nullptr ? a.expert_scale[e] : 1.0F;
        }
        float m = NegInf;
        if (!a.sigmoid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + 32 * i < a.experts) m = fmaxf(m, l[i]);
            }
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, o));
        }
        if (g_frt_on != 0 && threadIdx.x == 0) g_frt_sub[0] = frt_now() + (l[0] > 1e30F ? 1 : 0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e  = lane + 32 * i;
            float score  = 0.0F;
            unsigned key = 0U;
            if (e < a.experts) {
                score = a.sigmoid ? 1.0F / (1.0F + expf(-l[i])) : expf(l[i] - m);
                z += a.sigmoid ? 0.0F : score;
                const float r = score + bias[i];
                key           = rank_key(r != r ? NegInf : r);
            }
            score_s[warp * kFastExperts + e]  = score;
            escale_s[warp * kFastExperts + e] = escale[i];
            key_s[warp * kFastExperts + e]    = key;
        }
        if (!a.sigmoid) {
            for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffU, z, o);
        }
    }
    __syncthreads();
    if (g_frt_on != 0 && threadIdx.x == 0) g_frt_sub[1] = frt_now();
    // 2. Each warp's top-k of its token's slice: C candidates a lane as (key, ~id), 0 absent. With
    // one warp a token (T >= 3) these are the token's picks.
    int my_id = 0;
    if (warp < T * Wpt) {
        const int token = warp / Wpt;
        const int base  = (warp % Wpt) * 32 * C;
        unsigned long long c[C];
#pragma unroll
        for (int j = 0; j < C; ++j) {
            const int e      = base + 32 * j + lane;
            const unsigned k = key_s[token * kFastExperts + e];
            c[j]             = k == 0U ? 0ULL
                                       : (static_cast<unsigned long long>(k) << 32) | static_cast<unsigned>(~e);
        }
        sort_desc(c);
        unsigned long long mine = 0ULL;
        for (int k = 0; k < a.top_k; ++k) {
            const unsigned long long top = warp_max64(c[0]);
            if (c[0] == top) {
#pragma unroll
                for (int j = 0; j + 1 < C; ++j) c[j] = c[j + 1];
                c[C - 1] = 0ULL;
            }
            if (lane == k) mine = top;
        }
        if constexpr (Wpt == 1) {
            if (lane < a.top_k) my_id = static_cast<int>(~static_cast<unsigned>(mine));
        } else if (lane < kFastTopK) {
            picks[warp * kFastTopK + lane] = mine;
        }
    }
    if (g_frt_on != 0 && threadIdx.x == 0) g_frt_sub[2] = frt_now();
    // 3. Token `warp`'s top-k of its warps' picks, then select_token_lanes' weights.
    if constexpr (Wpt > 1) {
        __syncthreads();
        if (warp < T) {
            unsigned long long v =
                lane < Wpt * kFastTopK ? picks[warp * Wpt * kFastTopK + lane] : 0ULL;
            for (int k = 0; k < a.top_k; ++k) {
                const unsigned long long top = warp_max64(v);
                if (v == top) v = 0ULL;
                if (lane == k) my_id = static_cast<int>(~static_cast<unsigned>(top));
            }
        }
    }
    if (warp < T) {
        float my_score       = score_s[warp * kFastExperts + my_id];
        const float my_scale = escale_s[warp * kFastExperts + my_id];
        if (!a.sigmoid) my_score /= z;
        float picked_sum = 0.0F;
        for (int k = 0; k < a.top_k; ++k) picked_sum += __shfl_sync(0xffffffffU, my_score, k);
        if (lane < a.top_k) {
            float w = a.renormalize ? my_score / picked_sum : my_score;
            w *= a.routed_scale;
            if (a.expert_scale != nullptr) w *= my_scale;
            a.ids[static_cast<std::int64_t>(warp) * a.top_k + lane]     = my_id;
            a.weights[static_cast<std::int64_t>(warp) * a.top_k + lane] = w;
            ids_shared[warp * a.top_k + lane]                           = my_id;
        }
    }
}

// The route ticket (`ticket`, Route only) is one int of the arena's ticket page (zero since the
// page was made, #889) or of the call's workspace (zeroed by the call in stream order), zero when
// the grid starts; the last CTA sets it back. Not a device global (#882): two engines' routers in
// flight on one GPU each count on their own.
template <int T, bool Route, bool Staged>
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
    const bool frt = Route && g_frt_on != 0;
    if (frt && threadIdx.x == 0) atomicMin(&g_frt_min, frt_now());
    pdl::wait_for_dependencies();
    if (frt && threadIdx.x == 0) atomicMax(&g_frt_wait, frt_now());
    // Routing, the next launch is the expert kernel, which waits for the route: no trigger, so it
    // launches as the last CTA exits after the plan. Triggered early, its CTAs sat resident on the
    // SMs through the router and the shared expert's kernels on the branch stream waited behind
    // them (RTX 5090, Qwen3.6-35B C=4: the layer 80.5 -> 87.3 us; #617 K).
    if (!Route && threadIdx.x == 0) pdl::trigger_dependents();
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
    if (frt && threadIdx.x == 0) atomicMax(&g_frt_xs, frt_now());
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
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffU, v, o);
        if (lane == 0 && live) {
            float bias = 0.0F;
            if (a.bias != nullptr) {
                bias = a.bias_bf16
                           ? __bfloat162float(static_cast<const __nv_bfloat16*>(a.bias)[row])
                           : static_cast<const float*>(a.bias)[row];
            }
            a.out_f32[static_cast<std::int64_t>(t) * a.rows + row] = v + bias;
        }
    }
    if constexpr (Route) {
        // Every CTA's logits out before its ticket; the last one reads them all. Each warp's lane
        // 0 stores its rows: every thread's fence, then the barrier, before thread 0 counts the
        // CTA in (without it a CTA counted itself in while its other warps were still summing,
        // and the last CTA routed on the logits buffer's previous bytes). x's staging is done
        // (the barrier), so its shared memory holds the ids and the job offsets.
        __threadfence();
        __syncthreads();
        if (frt && threadIdx.x == 0) atomicMax(&g_frt_dot, frt_now());
        bool last = false;
        if (threadIdx.x == 0) {
            last = atomicAdd(ticket, 1) == static_cast<int>(gridDim.x) - 1;
            if (last) *ticket = 0;
        }
        if (!__syncthreads_or(last)) return;
        const unsigned long long t_ticket = frt ? frt_now() : 0;
        __threadfence();
        int* ids     = reinterpret_cast<int*>(router_smem);
        int* jobs_at = ids + 32;
        if constexpr (T <= kRouterSimtWarps) {
            select_fast<T>(s, warp, lane, router_smem + 64 * sizeof(int), ids);
        }
        __syncthreads();
        const unsigned long long t_sel = frt ? frt_now() : 0;
        if (frt && threadIdx.x == 0) {
            atomicAdd(&g_frt_acc[8], g_frt_sub[0] - t_ticket);
            atomicAdd(&g_frt_acc[9], g_frt_sub[1] - g_frt_sub[0]);
            atomicAdd(&g_frt_acc[10], g_frt_sub[2] - g_frt_sub[1]);
            atomicAdd(&g_frt_acc[11], t_sel - g_frt_sub[2]);
        }
        if (warp == 0) plan_warp(p, lane, ids, jobs_at);
        if (frt && threadIdx.x == 0) {
            const unsigned long long t_end = frt_now();
            __threadfence();
            const unsigned long long mn = atomicAdd(&g_frt_min, 0ULL),
                                     wt = atomicAdd(&g_frt_wait, 0ULL),
                                     xs = atomicAdd(&g_frt_xs, 0ULL),
                                     dt = atomicAdd(&g_frt_dot, 0ULL);
            atomicAdd(&g_frt_acc[0], wt - mn);
            atomicAdd(&g_frt_acc[1], xs - wt);
            atomicAdd(&g_frt_acc[2], dt - xs);
            atomicAdd(&g_frt_acc[3], t_ticket - dt);
            atomicAdd(&g_frt_acc[4], t_sel - t_ticket);
            atomicAdd(&g_frt_acc[5], t_end - t_sel);
            atomicAdd(&g_frt_acc[6], 1ULL);
            atomicAdd(&g_frt_acc[7], t_end - mn);
            atomicExch(&g_frt_min, ~0ULL);
            atomicExch(&g_frt_wait, 0ULL);
            atomicExch(&g_frt_xs, 0ULL);
            atomicExch(&g_frt_dot, 0ULL);
        }
    }
}

template <int T, bool Route, bool Staged>
void launch_route(const GemmArgs& args, const SelectArgs& select, const PlanArgs& plan, int* ticket,
                  cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((args.rows + kRouterSimtWarps - 1) / kRouterSimtWarps));
    // The route's ids and job offsets reuse x's staging: 64 ints, then the fast selection's
    // scores, keys and picks.
    const std::size_t route_smem =
        64 * sizeof(int) + (T <= kRouterSimtWarps ? fast_select_smem_bytes(T) : std::size_t{0});
    const std::size_t smem = std::max<std::size_t>(Staged ? router_simt_smem_bytes(T, args.w.k) : 0,
                                                   Route ? route_smem : 0);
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
    if (select != nullptr) {
        if (staged) {
            launch_route<T, true, true>(args, *select, *plan, ticket, stream);
        } else {
            launch_route<T, true, false>(args, *select, *plan, ticket, stream);
        }
    } else if (staged) {
        launch_route<T, false, true>(args, SelectArgs{}, PlanArgs{}, nullptr, stream);
    } else {
        launch_route<T, false, false>(args, SelectArgs{}, PlanArgs{}, nullptr, stream);
    }
}

__global__ void l2_prefetch_kernel(const char* p, std::size_t bytes) {
    for (std::size_t at = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 128;
         at < bytes; at += static_cast<std::size_t>(gridDim.x) * blockDim.x * 128) {
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p + at));
    }
}

} // namespace

void launch_l2_prefetch(const void* p, std::size_t bytes, cudaStream_t stream) {
    l2_prefetch_kernel<<<32, 256, 0, stream>>>(static_cast<const char*>(p), bytes);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
void frt_report() {
    unsigned long long acc[12] = {};
    if (cudaMemcpyFromSymbol(acc, g_frt_acc, sizeof(acc)) != cudaSuccess || acc[6] == 0) return;
    const double n = static_cast<double>(acc[6]);
    std::fprintf(stderr,
                 "FRT router n %.0f: wait %.3f xstage %.3f dot %.3f ticket %.3f select %.3f plan "
                 "%.3f total %.3f us\n",
                 n, acc[0] / n / 1e3, acc[1] / n / 1e3, acc[2] / n / 1e3, acc[3] / n / 1e3,
                 acc[4] / n / 1e3, acc[5] / n / 1e3, acc[7] / n / 1e3);
    std::fprintf(stderr,
                 "FRT select: fence+loads+max %.3f scores+sync %.3f slices %.3f merge+weights "
                 "%.3f us
                 ",
                     acc[8] /
                     n / 1e3,
                 acc[9] / n / 1e3, acc[10] / n / 1e3, acc[11] / n / 1e3);
}
} // namespace

void launch_router_simt(const GemmArgs& args, cudaStream_t stream, const SelectArgs* select,
                        const PlanArgs* plan, int* route_ticket) {
    static const bool frt_once = [] {
        if (std::getenv("NINFERNO_FRT_TIMING") == nullptr) return false;
        const int one = 1;
        CUDA_CHECK(cudaMemcpyToSymbol(g_frt_on, &one, sizeof(one)));
        std::atexit(frt_report);
        return true;
    }();
    (void)frt_once;
    if (select != nullptr &&
        (plan == nullptr || plan->assignments > 32 || select->tokens > kRouterSimtWarps ||
         select->experts > kRouterRouteExperts || select->top_k > kRouterRouteTopK)) {
        throw std::invalid_argument(
            "moe: the router routes at most 32 assignments of at most 256 experts, top-k <= 8");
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
