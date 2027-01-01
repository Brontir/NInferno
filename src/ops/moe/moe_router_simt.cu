// The generic MoE's router at decode and verify widths (T = 1..8), and with it the selection of
// each token's experts and the plan of their slots (moe_route_short.cuh): one launch.
//
// Two kinds of CTAs in one grid:
//   - E / warps of them read the BF16 router, a warp a row. x is staged in shared memory (or read
//     from global memory past it), the dot products are FP32. The register-MMA router takes 16
//     rows a CTA: 16 CTAs for 256 experts on 170 SMs, each streaming 64 KB alone, 4.1 us per layer
//     in the Qwen3.6-35B decode census. A row's sum runs lane by lane over K in steps of 256 values
//     and closes with one butterfly: the order depends on K alone, so a token's logits are the same
//     at every T (decode and speculative verify agree), not those of the MMA router; the invariant
//     profile keeps that one.
//   - One routes. The others leave it their logits word by word and it waits for each
//     (await_logits), from a rehearsal of its own code on. When the CTA that finished last did this
//     instead, its fence, its ticket and its loads were three round trips to the L2 one after the
//     other, and its SM met the code then: DECISIONS 213.
// The first CTAs of rows quantize x for an R8 gate/up once their logits are out: the one that
// routes needs longer than that. Done before the rows it held the logits back; CTAs of its own took
// their places on the SMs from the shared expert, which runs beside this grid (RTX 4060 Ti, one
// token: a layer 64.3 against 63.0 us).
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
// Steps of one turn of the loop over K. The code of twelve would be 18 KB longer at eight tokens
// and the kernel, 72 KB, longer than what an SM has of it at the start (moe_route_short.cuh).
constexpr int kTurnSteps = 4;
template <int T>
inline constexpr int kWarps = router_simt_warps(T);
// Warps that plan: one assignment a lane, top-k 8.
template <int T>
inline constexpr int kRoutePlanWarps = T <= 4 ? 1 : 2;

// What a row's CTA reads, first of the kernel's parameters: a small call's first steps are waits
// for the lines its parameters lie on.
struct RouterRows {
    const std::uint8_t* codes; // BF16 [rows, k]
    const __nv_bfloat16* x;    // [T, ldx]
    const void* bias;
    float* logits; // [T, rows]
    int k;
    int ldx;
    int rows;
    int ctas; // of rows
    int bias_bf16;
};

// The tasks of GemmArgs::xq, a thread each.
struct RouterQuantize {
    const __nv_bfloat16* x;
    std::int8_t* codes;
    float* scales;
    float* sums;
    int ldx, k, ld, lanes, group;
    int tasks;
};

// Route: 0, or the experts a lane of the routing CTA selects from (route_short's C).
template <int T, int Route, bool Staged, int Whole = 0>
__global__ __launch_bounds__(kWarps<T> * 32) void router_simt_kernel(RouterRows r, RouterQuantize q,
                                                                     SelectArgs s, PlanArgs p) {
    constexpr int kThreads = kWarps<T> * 32;
    extern __shared__ __align__(16) unsigned char router_smem[];
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int cta       = static_cast<int>(blockIdx.x);
    // A whole row fits one unrolled turn. The x vectors beside each weight in that turn
    // are independent loads, so its four warps can skip staging and the CTA barrier.
    static_assert(Whole >= 0 && Whole <= kSimtSteps);
    constexpr int kLoads = Whole ? Whole : kSimtSteps;
    constexpr int kTurn  = Whole ? Whole : kTurnSteps;
    const int k          = Whole ? Whole * 256 : r.k;
    const auto quantize  = [&](int from) {
        if (const int task = from * kThreads + tid; task < q.tasks) {
            quantize_x_task(q.x, q.ldx, q.k, q.ld, task, q.codes, q.scales, q.sums, q.lanes,
                             q.group);
        }
    };
    if (cta >= r.ctas) {
        pdl::wait_for_dependencies();
        if constexpr (Route != 0) {
            if (cta == r.ctas) {
                route_short<Route, kRoutePlanWarps<T>, true>(s, p, warp, lane, router_smem);
                return;
            }
        }
        quantize(cta - (Route != 0 ? 1 : 0));
        return;
    }
    const int row   = cta * kWarps<T> + warp;
    const bool live = row < r.rows;
    const auto* wrow =
        reinterpret_cast<const uint4*>(r.codes + static_cast<std::int64_t>(live ? row : 0) * k * 2);
    // The weights do not come from the previous kernel: the first steps' loads go out before the
    // programmatic wait, x and every store after it.
    uint4 wv[kLoads];
    const auto ask = [&](int base, int first) {
#pragma unroll
        for (int st = first; st < kLoads; ++st) {
            const int kk = base + st * 256 + lane * 8;
            wv[st]       = live && kk < k ? __ldcs(wrow + kk / 8) : make_uint4(0, 0, 0, 0);
        }
    };
    ask(0, 0);
    pdl::wait_for_dependencies();
    // Routing, the next launch is the expert kernel, which waits for the route: no trigger, so it
    // launches as the last CTA exits after the plan. Triggered early, its CTAs sat resident on the
    // SMs through the router and the shared expert's kernels on the branch stream waited behind
    // them (RTX 5090, Qwen3.6-35B C=4: the layer 80.5 -> 87.3 us; #617 K).
    if (Route == 0 && tid == 0) pdl::trigger_dependents();
    // Staged: x in shared memory; otherwise (T x K past the default shared memory) each warp reads
    // it from global memory, the same values in the same order.
    auto* xs = reinterpret_cast<uint4*>(router_smem);
    if constexpr (Staged) {
        // A thread's words of every token, all asked for before the first is stored.
        constexpr int kWords = (kLoads * 32 + kThreads - 1) / kThreads;
        const int words      = k / 8;
        for (int from = tid; from < words; from += kWords * kThreads) {
            uint4 v[T][kWords];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const auto* xt =
                    reinterpret_cast<const uint4*>(r.x + static_cast<std::int64_t>(t) * r.ldx);
#pragma unroll
                for (int j = 0; j < kWords; ++j) {
                    if (from + j * kThreads < words) v[t][j] = xt[from + j * kThreads];
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
#pragma unroll
                for (int j = 0; j < kWords; ++j) {
                    if (from + j * kThreads < words) xs[t * words + from + j * kThreads] = v[t][j];
                }
            }
        }
        __syncthreads();
    }
    const uint4* xr = Staged ? xs : reinterpret_cast<const uint4*>(r.x);
    const int xld   = (Staged ? k : r.ldx) / 8;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0F;
#pragma unroll 1
    for (int base = 0; base < k; base += kTurn * 256) {
#pragma unroll
        for (int st = 0; st < kTurn; ++st) {
            const int kk = base + st * 256 + lane * 8;
            if (kk >= k) break;
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv[st]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint4 xv = xr[static_cast<std::int64_t>(t) * xld + kk / 8];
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
#pragma unroll
        for (int st = 0; st < kLoads - kTurn; ++st) wv[st] = wv[st + kTurn];
        if constexpr (!Whole) ask(base + kTurn * 256, kLoads - kTurn);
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
    if (lane == 0 && live) {
        float bias = 0.0F;
        if (r.bias != nullptr) {
            bias = r.bias_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(r.bias)[row])
                               : static_cast<const float*>(r.bias)[row];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float* at = r.logits + static_cast<std::int64_t>(t) * r.rows + row;
            if constexpr (Route != 0) {
                leave_logit(at, acc[t] + bias);
            } else {
                *at = acc[t] + bias;
            }
        }
    }
    quantize(cta);
}

template <int T, int Route, bool Staged, int Whole = 0>
void launch_route(const GemmArgs& args, const SelectArgs& select, const PlanArgs& plan,
                  cudaStream_t stream) {
    constexpr int kThreads = kWarps<T> * 32;
    RouterRows r{};
    r.codes     = args.w.codes;
    r.x         = static_cast<const __nv_bfloat16*>(args.x);
    r.bias      = args.bias;
    r.logits    = args.out_f32;
    r.k         = args.w.k;
    r.ldx       = args.ldx;
    r.rows      = args.rows;
    r.ctas      = (args.rows + kWarps<T> - 1) / kWarps<T>;
    r.bias_bf16 = args.bias_bf16;
    RouterQuantize q{};
    int ctas = r.ctas + (Route != 0 ? 1 : 0);
    if (args.xq != nullptr) {
        q.x      = static_cast<const __nv_bfloat16*>(args.xq);
        q.codes  = args.xq_codes;
        q.scales = args.xq_scales;
        q.sums   = args.xq_sums;
        q.ldx    = args.xq_ldx;
        q.k      = args.xq_k;
        q.ld     = args.xq_ld;
        q.lanes  = args.xq_lanes;
        q.group  = args.xq_group;
        q.tasks  = args.tokens * (args.xq_ld / 32);
        ctas += std::max((q.tasks + kThreads - 1) / kThreads - r.ctas, 0);
    }
    std::size_t smem = Staged ? router_simt_smem_bytes(T, args.w.k) : 0;
    if constexpr (Route != 0) {
        smem = std::max(smem, route_short_smem_bytes<Route, kRoutePlanWarps<T>>(T));
    }
    const auto kernel = router_simt_kernel<T, Route, Staged, Whole>;
    // Urgent: a decode layer's shared expert runs beside it on the branch stream (moe.cpp
    // shared_branch), and its pending CTAs otherwise go first.
    CUDA_CHECK(pdl::launch({dim3(static_cast<unsigned>(ctas)), dim3(kThreads), smem, stream},
                           args.pdl != 0, true, kernel, r, q, select, plan));
}

template <int T>
void launch_t(const GemmArgs& args, const SelectArgs* select, const PlanArgs* plan,
              cudaStream_t stream) {
    const bool staged = router_simt_smem_bytes(T, args.w.k) <= kStaticSharedBytesPerBlock;
    const auto launch = [&]<int Route>() {
        const SelectArgs s = select != nullptr ? *select : SelectArgs{};
        const PlanArgs p   = plan != nullptr ? *plan : PlanArgs{};
        // Two full four-step turns and the next complete stripe. At most four tokens:
        // the wider unroll still fits a 64 KiB instruction window. The direct loads read
        // r.ldx, so the input pitch need not equal K. Other sizes keep the loop above.
        // Not on RTX 50: on an RTX 5090 one to three tokens gain nothing by it, four lose 0.3 to
        // 0.5 us a layer, and two chats lost 0.6 %. Not measured before RTX 30.
        if constexpr (Route != 0 && T <= 4 && NINFERNO_BUILD_ARCH >= 80 &&
                      NINFERNO_BUILD_ARCH < 120) {
            if (args.w.k == 8 * 256) return launch_route<T, Route, false, 8>(args, s, p, stream);
            if (args.w.k == 9 * 256) return launch_route<T, Route, false, 9>(args, s, p, stream);
        }
        if (staged) {
            launch_route<T, Route, true>(args, s, p, stream);
        } else {
            launch_route<T, Route, false>(args, s, p, stream);
        }
    };
    if (select == nullptr) {
        launch.template operator()<0>();
    } else if (select->experts <= 128) {
        launch.template operator()<4>();
    } else {
        launch.template operator()<8>();
    }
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
                        const PlanArgs* plan) {
    // The CTA that routes waits for every logit it is told of.
    if (select != nullptr &&
        (plan == nullptr || select->logits != args.out_f32 || select->tokens != args.tokens ||
         select->experts != args.rows || !short_route(select->experts, select->top_k))) {
        throw std::invalid_argument("moe: the router routes its own call, of at most 256 experts "
                                    "and top-k 8");
    }
    switch (args.tokens) {
    case 1:
        launch_t<1>(args, select, plan, stream);
        return;
    case 2:
        launch_t<2>(args, select, plan, stream);
        return;
    case 3:
        launch_t<3>(args, select, plan, stream);
        return;
    case 4:
        launch_t<4>(args, select, plan, stream);
        return;
    case 5:
        launch_t<5>(args, select, plan, stream);
        return;
    case 6:
        launch_t<6>(args, select, plan, stream);
        return;
    case 7:
        launch_t<7>(args, select, plan, stream);
        return;
    case 8:
        launch_t<8>(args, select, plan, stream);
        return;
    default:
        throw std::invalid_argument("moe: the SIMT router takes 1..8 tokens");
    }
}

} // namespace ninferno::ops::detail::moe
