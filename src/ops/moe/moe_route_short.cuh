// The route of a short MoE call, its selection and its plan: of up to eight tokens on a CTA of the
// router's grid (moe_router_simt.cu), of up to kPlanWarps in a launch of their own (moe_route.cu).
//
// select_token and plan_body give the same results bit for bit, by chains of dependent steps that a
// warp mostly waits on: a warp maximum a pick, eight exponentials one after the other, two scans
// over the experts (RTX 4060 Ti, 256 experts, top-8, eight tokens: 8.1k and 5.1k clocks). Here a
// rank is a count and a slot is a population count, on lanes that work at the same time.
//
// This code runs once a call, and other kernels run between two calls, so an SM never has it. The
// first 64 KB of a kernel's code (32 on Turing) are there when it starts; the rest comes as it
// runs, an instruction in 4 to 6 clocks from the L2 and in 10 to 13 from the DRAM, where one the SM
// has takes 1.5 to 3 (RTX 3060 to 5090). Hence a kernel for each C, and a rehearsal: while the
// router's CTAs sum, the CTA that will route runs the selection on one warp and the plan on others
// over made-up logits, and stores none of it (`dry`); its SM then has the code when the logits
// come.
#pragma once

#include "ops/moe/moe_internal.h"

#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::moe {

// Value p of N lies at v[order_place<N>(p)]: each of the N / 4 16-byte loads holds values N / 4
// apart, so order_mask's four chains of bits come out in p's order.
template <int N>
__host__ __device__ constexpr int order_place(int p) {
    return (p % (N / 4)) * 4 + p / (N / 4);
}

// Bit p: value p of the N at v is greater than `mine` (Below: less). The sign of the difference
// says so without a predicate, and no chain is longer than N / 4. Equal values set no bit.
template <int N, bool Below>
__device__ __forceinline__ unsigned order_mask(const float* v, float mine) {
    constexpr int R = N / 4;
    unsigned m0 = 0U, m1 = 0U, m2 = 0U, m3 = 0U;
#pragma unroll
    for (int j = R - 1; j >= 0; --j) {
        const float4 q = reinterpret_cast<const float4*>(v)[j];
        m0             = __funnelshift_l(__float_as_uint(Below ? q.x - mine : mine - q.x), m0, 1);
        m1             = __funnelshift_l(__float_as_uint(Below ? q.y - mine : mine - q.y), m1, 1);
        m2             = __funnelshift_l(__float_as_uint(Below ? q.z - mine : mine - q.z), m2, 1);
        m3             = __funnelshift_l(__float_as_uint(Below ? q.w - mine : mine - q.w), m3, 1);
    }
    return m0 | (m1 << R) | (m2 << (2 * R)) | (m3 << (3 * R));
}

// The warp's largest number, NaN ignored (fmaxf's rule): one reduction from sm_80 on.
__device__ __forceinline__ float warp_max_number(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // A float's bits, those of a negative one but its sign inverted, order as integers do.
    const auto flip = [](int i) { return i ^ ((i >> 31) & 0x7fffffff); };
    const int i     = flip(__float_as_int(fmaxf(v, -CUDART_INF_F)));
    return __int_as_float(flip(__reduce_max_sync(0xffffffffU, i)));
#else
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, o));
    return v;
#endif
}

// What select_short keeps of one token in shared memory, C experts a lane.
template <int C>
struct ShortSelect {
    float rank[32 * C];  // by expert: the value the selection orders by
    float score[32 * C]; // where it is not the rank (sigmoid scores, a selection bias)
    float heads[32], list[8 * C], last[32];
    int from[8], from_pair[8];
    int pick_id[8];
    float pick_score[8], pick_scale[8];
};

// The selection of one token on one warp, of at most 32 C experts and top-k 8.
//
// A pick is an expert that fewer than top_k others precede (a higher rank, then the lower id), and
// their number is its place. Counting every pair of 256 experts takes a lane 2048 comparisons, so
// whole groups go first: a lane's group is C consecutive experts, its head their best rank, and a
// group whose head eight others precede holds no pick. The eight groups left are counted again as
// 32 pairs (C 8) or as 32 experts (C 4), the eight pairs left as 16 experts. Groups, pairs and
// experts stay in id order, so of equal values the lower place is the lower id.
//
// x: the lane's logits, experts lane, lane + 32, ... scale_s: 32 C floats, one copy for the CTA.
// words[token * k + place]: the pick, its token from bit 16 on (plan_short's input).
template <int C>
__device__ __forceinline__ void select_short(const SelectArgs& a, int token, int lane,
                                             float (&x)[C], ShortSelect<C>& s, float* scale_s,
                                             int* words, bool dry) {
    static_assert(C == 4 || C == 8);
    constexpr int N       = C == 8 ? 16 : 32; // the experts of the last count, one a lane
    const float NegInf    = -CUDART_INF_F;
    const unsigned before = (1U << lane) - 1U;
    const bool plain      = !a.sigmoid && a.selection_bias == nullptr; // a rank is its score
    float bias[C];
#pragma unroll
    for (int i = 0; i < C; ++i) bias[i] = 0.0F;
    if (a.selection_bias != nullptr) {
#pragma unroll
        for (int i = 0; i < C; ++i) {
            const int e = lane + 32 * i;
            if (e < a.experts) bias[i] = a.selection_bias[e];
        }
    }
    if (a.expert_scale != nullptr) {
        // Every warp of the CTA writes the same values.
#pragma unroll
        for (int i = 0; i < C; ++i) {
            const int e = lane + 32 * i;
            if (e < a.experts) scale_s[e] = a.expert_scale[e];
        }
    }
    // The scores and their sum as select_token_lanes adds it: lane l experts l, l + 32, ..., then
    // the butterfly, whose five steps lie between the counts' own (sum_step).
    float z = 0.0F, other = 0.0F;
    if (a.sigmoid) {
#pragma unroll
        for (int i = 0; i < C; ++i) x[i] = 1.0F / (1.0F + expf(-x[i]));
    } else {
        float m = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
        if constexpr (C == 8) m = fmaxf(m, fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7])));
        m = warp_max_number(m);
#pragma unroll
        for (int i = 0; i < C; ++i) x[i] = expf(x[i] - m);
    }
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int e = lane + 32 * i;
        z += x[i];
        s.rank[e] = e < a.experts ? fmaxf(x[i] + bias[i], NegInf) : NegInf; // NaN last
    }
    if (!plain) {
#pragma unroll
        for (int i = 0; i < C; ++i) s.score[lane + 32 * i] = x[i];
    }
    __syncwarp();
    // Ends the butterfly's last step and starts the one over o lanes (0: none).
    const auto sum_step = [&](int o) {
        if (o < 16) z += other;
        if (o > 0) other = __shfl_xor_sync(0xffffffffU, z, o);
    };
    // The eight lanes whose heads come first, equal heads by the lane.
    const auto best_heads = [&](float head) {
        s.heads[order_place<32>(lane)] = head;
        __syncwarp();
        const unsigned above = order_mask<32, false>(s.heads, head);
        int n                = __popc(above);
        unsigned kept        = __ballot_sync(0xffffffffU, n < 8);
        // Eight lanes, unless another head equals the eighth: then not one lane has rank 7.
        const unsigned eighth = __ballot_sync(0xffffffffU, n == 7);
        if (eighth == 0U || (eighth & (eighth - 1U)) != 0U) {
            n += __popc(~(above | order_mask<32, true>(s.heads, head)) & before);
            kept = __ballot_sync(0xffffffffU, n < 8);
        }
        return kept;
    };
    sum_step(16);
    const auto* group = reinterpret_cast<const float4*>(s.rank + C * lane); // experts C lane ...
    const float4 g    = group[0];
    const float4 h    = C == 8 ? group[1] : g;
    sum_step(8);
    float head = fmaxf(fmaxf(g.x, g.y), fmaxf(g.z, g.w));
    if constexpr (C == 8) head = fmaxf(head, fmaxf(fmaxf(h.x, h.y), fmaxf(h.z, h.w)));
    sum_step(4);
    unsigned kept = best_heads(head);
    sum_step(2);
    int at = __popc(kept & before);
    if ((kept >> lane) & 1U) {
        if constexpr (C == 8) {
            reinterpret_cast<float4*>(s.list)[2 * at]     = g;
            reinterpret_cast<float4*>(s.list)[2 * at + 1] = h;
        } else {
            s.last[order_place<N>(4 * at)]     = g.x;
            s.last[order_place<N>(4 * at + 1)] = g.y;
            s.last[order_place<N>(4 * at + 2)] = g.z;
            s.last[order_place<N>(4 * at + 3)] = g.w;
        }
        s.from[at] = C * lane;
    }
    __syncwarp();
    sum_step(1);
    const int l = lane & (N - 1);
    int id;
    if constexpr (C == 8) {
        const float2 pair = reinterpret_cast<const float2*>(s.list)[lane];
        id                = s.from[lane >> 2] + 2 * (lane & 3);
        sum_step(0);
        kept = best_heads(fmaxf(pair.x, pair.y));
        at   = __popc(kept & before);
        if ((kept >> lane) & 1U) {
            s.last[order_place<N>(2 * at)]     = pair.x;
            s.last[order_place<N>(2 * at + 1)] = pair.y;
            s.from_pair[at]                    = id;
        }
        __syncwarp();
        id = s.from_pair[l >> 1] + (l & 1);
    } else {
        id = s.from[l >> 2] + (l & 3);
        sum_step(0);
    }
    const float rank     = s.last[order_place<N>(l)];
    const unsigned above = order_mask<N, false>(s.last, rank);
    const unsigned equal = ~(above | order_mask<N, true>(s.last, rank));
    const int n          = __popc(above) + __popc(equal & ((1U << l) - 1U));
    if (lane < N && n < a.top_k) {
        s.pick_id[n]    = id;
        s.pick_score[n] = plain ? rank : s.score[id];
        if (a.expert_scale != nullptr) s.pick_scale[n] = scale_s[id];
    }
    __syncwarp();
    // Lane k writes pick k: its score over the sum, the picks' summed in their order.
    const int k = lane & 7;
    id          = s.pick_id[k];
    float w     = s.pick_score[k];
    if (!a.sigmoid) w /= z;
    if (a.renormalize) {
        if (lane < 8) s.pick_score[k] = w;
        __syncwarp();
        const auto* q  = reinterpret_cast<const float4*>(s.pick_score);
        const float4 u = q[0], v = q[1];
        const float r[] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
        float sum       = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < a.top_k) sum += r[i];
        }
        w /= sum;
    }
    if (lane < a.top_k) {
        w *= a.routed_scale;
        if (a.expert_scale != nullptr) w *= s.pick_scale[k];
        const int place = token * a.top_k + lane;
        if (!dry) {
            a.ids[place]     = id;
            a.weights[place] = w;
        }
        words[place] = id | (token << 16);
    }
}

inline constexpr int kPlanSlices = 10; // the bits of an expert
static_assert(kMaxExperts <= 1 << kPlanSlices);

// plan_body's plan of at most 32 W assignments on warps 0 .. W - 1 of a CTA, one assignment a
// lane; words[x] is assignment x's expert and, from bit 16, its token. Bit b of 32 experts is one
// ballot, so a lane compares its expert with 32 others at once, bit by bit: the assignments of
// lower experts and its own expert's earlier ones give its slot, an expert's first assignment
// writes the expert's jobs, and those of the lower experts' firsts come before. Every thread of
// the CTA comes here (the W warps show each other their ballots across its barriers) with `sm`,
// 16 W ints; in a rehearsal (`dry`) without the barriers.
template <int W>
__device__ __forceinline__ void plan_short(const PlanArgs& a, int warp, int lane, const int* words,
                                           unsigned* sm, bool dry = false) {
    const bool plans = warp >= 0 && warp < W;
    const int x      = 32 * warp + lane;
    const bool valid = plans && x < a.assignments;
    const int word   = valid ? words[x] : 0;
    const int e      = word & 0xffff;
    unsigned bit[kPlanSlices], set[W][12];
    if (plans) {
        unsigned own[12] = {};
#pragma unroll
        for (int b = 0; b < kPlanSlices; ++b) {
            bit[b] =
                static_cast<unsigned>(static_cast<int>(static_cast<unsigned>(e) << (31 - b)) >> 31);
            own[b] = __ballot_sync(0xffffffffU, bit[b] != 0U);
        }
        if constexpr (W > 1) {
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const unsigned* s                          = own + 4 * i;
                    reinterpret_cast<uint4*>(sm)[3 * warp + i] = make_uint4(s[0], s[1], s[2], s[3]);
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < kPlanSlices; ++b) set[0][b] = own[b];
        }
    }
    if constexpr (W > 1) {
        if (!dry) __syncthreads();
    }
    unsigned lower[W];
    int slot = 0, count = 0;
    bool first = valid;
    if (plans) {
        if constexpr (W > 1) {
#pragma unroll
            for (int i = 0; i < 3 * W; ++i) {
                const uint4 q = reinterpret_cast<const uint4*>(sm)[i];
                unsigned* s   = set[i / 3] + 4 * (i % 3);
                s[0] = q.x, s[1] = q.y, s[2] = q.z, s[3] = q.w;
            }
        }
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const int n         = a.assignments - 32 * w;
            const unsigned live = n >= 32 ? 0xffffffffU : n <= 0 ? 0U : (1U << n) - 1U;
            unsigned low = 0U, same = live;
#pragma unroll
            for (int b = 0; b < kPlanSlices; ++b) {
                const unsigned differ = set[w][b] ^ bit[b];
                low                   = (differ & bit[b]) | (~differ & low);
                same &= ~differ;
            }
            lower[w]               = low & live;
            const unsigned earlier = w < warp ? same : w == warp ? same & ((1U << lane) - 1U) : 0U;
            slot += __popc(lower[w]) + __popc(earlier);
            count += __popc(same);
            first = first && earlier == 0U;
        }
        if (valid && !dry) {
            a.packed_token[slot] = word >> 16;
            a.slot_of[x]         = slot;
        }
    }
    // An expert's job j covers its tokens from j x job_columns on; one round a j that any may have.
    const int width = a.job_columns;
    int job = 0, total = 0, round = 0;
#pragma unroll 1
    for (int from = 0; from * a.top_k < a.assignments; from += width, round ^= W) {
        // Two places by turns: a warp may write the next round's before another has read this.
        unsigned* firsts = sm + 12 * W + round;
        if (plans) {
            const unsigned mine = __ballot_sync(0xffffffffU, first && from < count);
            if constexpr (W > 1) {
                if (lane == 0) firsts[warp] = mine;
            } else {
                job += __popc(mine & lower[0]);
                total += __popc(mine);
            }
        }
        if constexpr (W > 1) {
            if (!dry) __syncthreads();
            if (plans) {
#pragma unroll
                for (int w = 0; w < W; ++w) {
                    job += __popc(firsts[w] & lower[w]);
                    total += __popc(firsts[w]);
                }
            }
        }
    }
    if (!plans || dry) return;
#pragma unroll 1
    for (int from = 0; first && from < count; from += width, ++job) {
        a.job_expert[job] = e;
        a.job_begin[job]  = slot + from;
        a.job_count[job]  = min(width, count - from);
    }
    if (x == 0) *a.job_total = total;
    // The call's fused-combine tickets start at zero (PlanArgs::zero_tickets).
#pragma unroll 1
    for (int i = x; i < a.zero_count; i += 32 * W) a.zero_tickets[i] = 0;
}

// A logit that a router's CTA leaves for the one that routes: the word at `p` is there once a bit
// of it is set, so +0 goes as -0, which scores and ranks as +0 does. Relaxed, not weak: ptxas takes
// weak memory for unchanged within a kernel and drops the loop that waits for it.
__device__ __forceinline__ void leave_logit(float* p, float v) {
    const unsigned bits = __float_as_uint(v);
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(p),
                 "r"(bits == 0U ? 0x80000000U : bits));
}

__device__ __forceinline__ unsigned logit_bits(const float* p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// Waits for the lane's logits of the token whose words begin at `row`, and clears the words.
template <int C>
__device__ __forceinline__ void await_logits(float* row, int experts, int lane, float (&x)[C]) {
    unsigned bits[C];
    bool missing = true;
#pragma unroll 1
    for (unsigned spins = 0; missing; ++spins) {
        // A round trip to the L2 each, so some ten seconds: a CTA of the grid is not there.
        if (spins == 1U << 25) __trap();
#pragma unroll
        for (int i = 0; i < C; ++i) {
            const int e = lane + 32 * i;
            bits[i]     = e < experts ? logit_bits(row + e) : 1U;
        }
        missing = false;
#pragma unroll
        for (int i = 0; i < C; ++i) missing = missing || bits[i] == 0U;
        missing = __ballot_sync(0xffffffffU, missing) != 0U;
    }
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int e = lane + 32 * i;
        x[i]        = e < experts ? __uint_as_float(bits[i]) : -CUDART_INF_F;
        if (e < experts) row[e] = 0.0F;
    }
}

// One warp holds all assignments. No token visits an expert twice, so when a
// job can hold every token the first lane for each expert publishes its only job.
template <int C>
__device__ __forceinline__ void plan_one_job(const PlanArgs& a, int lane, const int* words,
                                             volatile unsigned* rehearsal = nullptr) {
    const bool valid    = lane < a.assignments;
    const int word      = rehearsal ? lane : valid ? words[lane] : 0;
    const int e         = word & 0xffff;
    const unsigned live = __ballot_sync(0xffffffffU, valid);
    unsigned lower      = 0;
#pragma unroll
    for (int b = 0; b < (C == 4 ? 7 : 8); ++b) {
        const bool bit     = (e >> b) & 1;
        const unsigned set = __ballot_sync(0xffffffffU, bit);
        lower              = bit ? (lower | ~set) : (lower & ~set);
    }
    lower &= live;
    const unsigned same    = __match_any_sync(0xffffffffU, e) & live;
    const unsigned earlier = same & ((1U << lane) - 1U);
    const unsigned heads   = __ballot_sync(0xffffffffU, valid && !earlier);
    if (rehearsal) {
        rehearsal[lane] = heads ^ lower ^ earlier;
        return;
    }
    if (lane == 0) *a.job_total = __popc(heads);
    if (valid) {
        const int slot       = __popc(lower) + __popc(earlier);
        a.packed_token[slot] = word >> 16;
        a.slot_of[lane]      = slot;
        if (!earlier) {
            const int job     = __popc(heads & lower);
            a.job_expert[job] = e;
            a.job_begin[job]  = slot;
            a.job_count[job]  = __popc(same);
        }
    }
}

// The route of a call of at most 32 C experts and top-k 8 on one CTA: warp t selects token t, the
// first W plan. Every thread comes here. Awaited: SelectArgs::logits are left by other CTAs of the
// same grid as this one waits for them (await_logits), and a rehearsal fills the wait.
template <int C, int W, bool Awaited, bool Single = false>
__device__ __forceinline__ void route_short(const SelectArgs& s, const PlanArgs& p, int warp,
                                            int lane, unsigned char* smem) {
    static_assert(!Awaited || !Single, "the SIMT router replays the general plan");
    auto* words = reinterpret_cast<int*>(smem);
    auto* sm    = reinterpret_cast<unsigned*>(words + 32 * W);
    auto* scale = reinterpret_cast<float*>(sm + 16 * W);
    auto* token = reinterpret_cast<ShortSelect<C>*>(scale + 32 * C);
    float x[C];
    if constexpr (Awaited) {
        // One body for both passes, so that the second finds the code of the first.
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const bool dry = pass == 0;
#pragma unroll
            for (int i = 0; i < C; ++i) x[i] = static_cast<float>(lane + 32 * i);
            if (!dry && warp < s.tokens) {
                await_logits<C>(const_cast<float*>(s.logits) +
                                    static_cast<std::int64_t>(warp) * s.experts,
                                s.experts, lane, x);
            }
            if (warp < (dry ? 1 : s.tokens)) {
                select_short<C>(s, warp, lane, x, token[warp], scale, words, dry);
            }
            if (!dry) __syncthreads();
            plan_short<W>(p, dry ? warp - 1 : warp, lane, words, sm, dry);
        }
    } else {
        if (warp < s.tokens) {
            const float* row = s.logits + static_cast<std::int64_t>(warp) * s.experts;
#pragma unroll
            for (int i = 0; i < C; ++i) {
                const int e = lane + 32 * i;
                x[i]        = e < s.experts ? row[e] : -CUDART_INF_F;
            }
            select_short<C>(s, warp, lane, x, token[warp], scale, words, false);
        }
        __syncthreads();
        if constexpr (Single) {
            for (int i = warp * 32 + lane; i < p.zero_count; i += blockDim.x) p.zero_tickets[i] = 0;
            if (warp == 0) plan_one_job<C>(p, lane, words);
        } else {
            plan_short<W>(p, warp, lane, words, sm);
        }
    }
}

template <int C, int W>
[[nodiscard]] constexpr std::size_t route_short_smem_bytes(int tokens) {
    return (48 * W + 32 * C) * sizeof(int) + tokens * sizeof(ShortSelect<C>);
}

} // namespace ninferno::ops::detail::moe
