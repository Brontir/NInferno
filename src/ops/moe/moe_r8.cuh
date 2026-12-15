#pragma once

// The grouped R8 (W8A8 decode) kernel of the generic MoE Op: codebook experts (IQ2_XXS, IQ2_XS,
// IQ2_S, IQ3_XXS, IQ3_S), the K-quants (Q3_K, Q4_K, Q5_K, Q6_K) and the 32-value ggml blocks
// (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS) at decode widths under an A8 expert policy
// (MoeWeights::expert_policy).
//
// It is the generic path's R8 (ops/generic/generic_r8.cuh, llama.cpp's MMVQ) with the MoE
// addressing of moe_gemm.cuh: blockIdx.y is a job (one expert and its slots, at most NT of them at
// these widths: a token selects an expert once), blockIdx.x a run of that expert's output rows.
// Every CTA quantizes its job's activation columns to int8 per 32 values into shared memory with
// the W4A8 quantizer's arithmetic (w4a8_quantize_block, as R8 does), while its first weight blocks
// are in flight. A warp owns kRows output rows (GateUp: each with its gate and up row), its lanes
// take whole 32-value blocks through the format's W4A8 codec (the grid read through L1 with
// __ldg: no per-CTA staging), eight dp4a per block and slot, and one butterfly ends each row.
// A slot's result depends on its own activation only: its bytes do not change with T or the job.
//
// A short K (a down bank's expert width: K 512 of Q5_K is eight loads of two blocks) would leave
// most of a warp's lanes idle, so the warp splits into 32 / a.r8_lanes groups of a.r8_lanes lanes
// (8 or 16, the fewest that cover the row's loads; moe.cpp r8_lanes), each on its own kRows rows,
// and a CTA covers that many times more rows. A lane then holds the same one load per row as at 32
// lanes and the butterfly adds the same values (the lanes past the loads hold +0): the bytes do
// not depend on the split.

#include "ops/generic/generic_r8.cuh"
#include "ops/moe/moe_gemm.cuh"

#include <cuda_bf16.h>

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::moe {

// The R8 codecs of a ggml_frag_v1 bank (core/ggml_frag.h): the published codec's decode over the
// same bytes, gathered from their fragment-order positions.
//   IQ3_XXS: sub-block ib's index bytes t = 0..7 sit at 32h + 8(t % 4) + 2(ib % 4) + t / 4
//            (h = ib / 4): four 2-byte loads, each holding bytes t and t + 4.
//   IQ2_S:   qs byte l of sub-block ib at 32h + 16(l % 2) + 2(ib % 4) + l / 2 and its sign byte
//            8 bytes further: two 2-byte loads each, holding bytes l and l + 2.
struct W4a8Iq3XxsFrag : generic::W4a8Iq3Xxs {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const int ib           = kb & 7;
        const auto* half       = reinterpret_cast<const unsigned short*>(
            a.codes + blk * 64 + 32 * (ib >> 2) + 2 * (ib & 3));
        const unsigned u0 = half[0], u1 = half[4], u2 = half[8], u3 = half[12];
        const unsigned lo = __byte_perm(u0, u1, 0x5140), hi = __byte_perm(u2, u3, 0x5140);
        return {make_uint2(__byte_perm(lo, hi, 0x5410), __byte_perm(lo, hi, 0x7632)),
                reinterpret_cast<const unsigned*>(a.high + blk * 32)[ib],
                reinterpret_cast<const unsigned short*>(a.scales)[blk]};
    }
};

struct W4a8Iq2SFrag : generic::W4a8Iq2S {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const int ib           = kb & 7;
        const std::uint8_t* cb = a.codes + blk * 72;
        const auto* half =
            reinterpret_cast<const unsigned short*>(cb + 32 * (ib >> 2) + 2 * (ib & 3));
        // Halfwords 0 / 8: qs bytes (0, 2) / (1, 3); 4 / 12: the same sign bytes.
        return {__byte_perm(half[0], half[8], 0x5140), __byte_perm(half[4], half[12], 0x5140),
                cb[64 + ib], a.high[blk * 8 + ib],
                reinterpret_cast<const unsigned short*>(a.scales)[blk]};
    }
};

//   Q4_K:    each 64-byte half of a superblock's 128 nibble bytes is 4 x 4-transposed by words
//            (new[16q + 4i + t] = old[16i + 4q + t]): sub-blocks 2p and 2p + 1 are the nibbles of
//            16-byte chunks i = 2(p % 2) and i + 1 of half p / 2, whose words q sit side by side
//            at 16q + 4i: four 8-byte loads.
//   Q4_0:    each whole 64-byte span of four blocks of a row is transposed the same way (block
//            kb % 4 = i, word q at 16q + 4i of its span); a row's last K/32 % 4 blocks stay
//            natural.
struct W4a8Q4KFrag : generic::W4a8Q45K<4> {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const std::uint8_t* b  = a.codes + blk * kBytes;
        const int p            = (kb & 7) >> 1;
        const std::uint8_t* q  = b + 16 + 64 * (p >> 1) + 8 * (p & 1);
        uint2 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = *reinterpret_cast<const uint2*>(q + 16 * i);
        Raw r;
        r.head = *reinterpret_cast<const uint4*>(b);
        r.qa   = make_uint4(w[0].x, w[1].x, w[2].x, w[3].x);
        r.qb   = make_uint4(w[0].y, w[1].y, w[2].y, w[3].y);
        r.ha = r.hb = make_uint4(0, 0, 0, 0);
        r.j         = static_cast<unsigned>(kb & 7);
        return r;
    }
};

struct W4a8Q40Frag : generic::W4a8Ggml32<generic::Ggml32::Q4_0> {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + kb;
        Raw r;
        if (kb < (a.groups_per_row & ~3)) {
            const auto* span =
                reinterpret_cast<const unsigned*>(a.codes + (blk - (kb & 3)) * 16) + (kb & 3);
            r.qs = make_uint4(span[0], span[4], span[8], span[12]);
        } else {
            r.qs = *reinterpret_cast<const uint4*>(a.codes + blk * 16);
        }
        r.qh = 0U;
        r.dm = reinterpret_cast<const unsigned short*>(a.scales)[blk];
        return r;
    }
};

// The fused combine (GemmArgs::combine_tickets): every CTA of a run of rows [r0, r1) counts
// itself in once its y stores are made visible; the run's last one adds, for each token and row,
// the token's experts in rank order with combine_kernel's arithmetic (fmaf by the routing weight
// from zero, then the residual), so the bytes are the separate combine's. It sets the ticket back
// to zero for the next call.
__device__ __forceinline__ void fused_combine_tail(const GemmArgs& a, int r0, int r1) {
    // Every thread's y stores before the CTA counts itself in (no static shared flag: the barrier
    // reduces it; a function-local __shared__ of a template cost each sm_89 kernel 48 KiB at -rdc
    // device link).
    __threadfence();
    __syncthreads();
    int mine = 0;
    if (threadIdx.x == 0) {
        mine = atomicAdd(a.combine_tickets + blockIdx.x, 1) + 1 == *a.job_total;
        if (mine) {
            a.combine_tickets[blockIdx.x] = 0;
            __threadfence();
        }
    }
    if (__syncthreads_or(mine) == 0) return;
    const CombineArgs& c = a.combine;
    const auto* y        = static_cast<const __nv_bfloat16*>(c.y);
    const int width      = r1 - r0;
    for (int task = static_cast<int>(threadIdx.x); task < c.tokens * width;
         task += static_cast<int>(blockDim.x)) {
        const int t          = task / width;
        const int h          = r0 + (task - t * width);
        const int* slots     = c.slot_of + static_cast<std::int64_t>(t) * c.top_k;
        const float* weights = c.weights + static_cast<std::int64_t>(t) * c.top_k;
        auto* out =
            static_cast<__nv_bfloat16*>(c.out) + static_cast<std::int64_t>(t) * c.hidden + h;
        float acc = 0.0F;
        for (int k = 0; k < c.top_k; ++k) {
            const float v =
                __bfloat162float(__ldcg(y + static_cast<std::int64_t>(slots[k]) * c.hidden + h));
            acc = fmaf(weights[k], v, acc);
        }
        if (c.add_residual) acc += __bfloat162float(*out);
        *out = __float2bfloat16_rn(acc);
    }
}

template <class C, class S, int NT, Stage St, bool kPre = false>
__global__ __launch_bounds__(S::kThreads) void moe_r8_kernel(GemmArgs a) {
    constexpr bool kRelocated = false;
#include "ops/moe/moe_r8_body.inc"
}

template <class C, class S, int NT, Stage St, bool kPre = false>
__global__ __launch_bounds__(S::kThreads) void relocated_moe_r8(GemmArgs a) {
    constexpr bool kRelocated = true;
#include "ops/moe/moe_r8_body.inc"
}

template <class C, class S, int NT, Stage St, bool kPre>
void launch_moe_r8_kernel(const GemmArgs& args, dim3 grid, std::size_t smem, cudaStream_t stream) {
    if (args.expert_codes != nullptr) {
        CUDA_CHECK(pdl::launch({grid, dim3(S::kThreads), smem, stream}, args.pdl != 0, false,
                               relocated_moe_r8<C, S, NT, St, kPre>, args));
        return;
    }
    CUDA_CHECK(pdl::launch({grid, dim3(S::kThreads), smem, stream}, args.pdl != 0, false,
                           moe_r8_kernel<C, S, NT, St, kPre>, args));
}

template <class C, class S, int NT, Stage St>
void launch_moe_r8_tokens(const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if constexpr (St != Stage::Down) {
        if (args.x_codes != nullptr)
            return launch_moe_r8_kernel<C, S, NT, St, true>(args, grid, 0, stream);
    }
    const auto smem = static_cast<std::size_t>(generic::r8_smem_bytes(NT, args.w.k, C::kMin));
    launch_moe_r8_kernel<C, S, NT, St, false>(args, grid, smem, stream);
}

template <class C, class S, Stage St>
void launch_moe_r8_schedule(int tokens, const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if (tokens <= 1) return launch_moe_r8_tokens<C, S, 1, St>(args, grid, stream);
    if (tokens <= 2) return launch_moe_r8_tokens<C, S, 2, St>(args, grid, stream);
    if (tokens <= 4) return launch_moe_r8_tokens<C, S, 4, St>(args, grid, stream);
    if (tokens <= 8) return launch_moe_r8_tokens<C, S, 8, St>(args, grid, stream);
    throw std::invalid_argument("moe R8: more than kR8Tokens tokens");
}

template <class C, Stage St>
void launch_moe_r8_stage(int schedule, int tokens, const GemmArgs& args, dim3 grid,
                         cudaStream_t stream) {
    switch (schedule) {
#define NINFERNO_MOE_R8_CASE(I, W, R)                                                              \
    case I:                                                                                        \
        launch_moe_r8_schedule<C, generic::R8Schedule<W, R>, St>(tokens, args, grid, stream);      \
        return;
        NINFERNO_MOE_R8_SCHEDULES(NINFERNO_MOE_R8_CASE)
#undef NINFERNO_MOE_R8_CASE
    default:
        throw std::invalid_argument("moe R8: unknown schedule");
    }
}

template <class C>
void launch_moe_r8(Stage stage, int schedule, int tokens, const GemmArgs& args, dim3 grid,
                   cudaStream_t stream) {
    switch (stage) {
    case Stage::GateUp:
        launch_moe_r8_stage<C, Stage::GateUp>(schedule, tokens, args, grid, stream);
        return;
    case Stage::Down:
        launch_moe_r8_stage<C, Stage::Down>(schedule, tokens, args, grid, stream);
        return;
    case Stage::Up:
        launch_moe_r8_stage<C, Stage::Up>(schedule, tokens, args, grid, stream);
        return;
    case Stage::Router:
        break;
    }
    throw std::invalid_argument("moe R8: the router runs on the register MMA");
}

} // namespace ninferno::ops::detail::moe
