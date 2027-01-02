#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
namespace ninferno::ops::detail::sparse {
constexpr int kSparseMoeRouterScoreRows=260;
constexpr int kHidden       = 2048;
constexpr int kExperts      = 256;
constexpr int kRouterRows   = 257;
constexpr int kTopK         = 8;
constexpr int kIntermediate = 512;

constexpr int kRouterBM      = 16;
constexpr int kRouterBN      = 64;
constexpr int kRouterBK      = 64;
constexpr int kRouterStages  = 2;
constexpr int kRouterWarps   = 8;
constexpr int kRouterThreads = 32 * kRouterWarps;

// Use the deeper stage when every block can run on a distinct SM. For a
// single wave, trade column reuse for a deeper K stage and fewer handoffs.
constexpr int kRouterNarrow = 32;
constexpr int kRouterBlocks = (kRouterRows + kRouterBM - 1) / kRouterBM;
// A call with work for half the board takes more rows a tile: each tile reads its tokens' whole
// activation, so three of them read a sixth of what seventeen do.
constexpr int kRouterWideBM     = 96;
constexpr int kRouterWideBlocks = (kRouterRows + kRouterWideBM - 1) / kRouterWideBM;

constexpr bool wide_router(int tokens, int sms) {
    return 2 * kRouterWideBlocks * ((tokens + kRouterBN - 1) / kRouterBN) >= sms;
}

constexpr bool narrow_router(int tokens, int sms) {
    const int columns = (tokens + kRouterNarrow - 1) / kRouterNarrow;
    return kRouterBlocks * columns <= sms;
}

template <int BM, int BN, int StageK>
__global__ __launch_bounds__(BN * 4, 2) void sparse_moe_prefill_router_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ scores, int tokens) {
    // The short native tile fits two 24 KiB stages. Without async copies retain
    // the smaller stage so a thread does not stage twelve packets through registers.
    constexpr int BK = StageK == 256 && !NINFERNO_HAS_CP_ASYNC ? 128 : StageK;
    static_assert(BK != 256 || BN == 32);
    static_assert(BM % 16 == 0 && BN % 8 == 0 && BK % 64 == 0 && kHidden % BK == 0);
    // Each warp produces eight tokens, preserving the original K16 MMA chain.
    __shared__ __align__(16) __nv_bfloat16 Ws[kRouterStages][BM * BK];
    __shared__ __align__(16) __nv_bfloat16 Xs[kRouterStages][BN * BK];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int row0   = static_cast<int>(blockIdx.x) * BM;
    const int token0 = static_cast<int>(blockIdx.y) * BN;

    constexpr int kTiles = BM / 16;
    float acc[kTiles][4]{};

    auto stage_inputs = [&](int stage, int kt) {
        const int k0 = kt * BK;
        for (int item = tid; item < BM * (BK / 8); item += BN * 4) {
            const int row   = item / (BK / 8);
            const int k8    = item - row * (BK / 8);
            const int rr    = row0 + row;
            auto* dst       = &Ws[stage][row * BK + gemm_swz64(row, k8 * 8)];
            const auto* src = weight +
                              static_cast<std::int64_t>(rr < kRouterRows ? rr : 0) * kHidden + k0 +
                              k8 * 8;
            cp_async_zfill<16, Cache::cg>(dst, src, rr < kRouterRows ? 16 : 0);
        }
        for (int item = tid; item < BN * (BK / 8); item += BN * 4) {
            const int col = item / (BK / 8);
            const int k8  = item - col * (BK / 8);
            const int tt  = token0 + col;
            auto* dst     = &Xs[stage][col * BK + gemm_swz64(col, k8 * 8)];
            const auto* src =
                x + static_cast<std::int64_t>(tt < tokens ? tt : 0) * kHidden + k0 + k8 * 8;
            cp_async_zfill<16, Cache::cg>(dst, src, tt < tokens ? 16 : 0);
        }
    };

#pragma unroll
    for (int stage = 0; stage < kRouterStages; ++stage) {
        stage_inputs(stage, stage);
        cp_commit();
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    constexpr int kUnroll = BK == 256 ? 2 : 1;
#pragma unroll kUnroll
    for (int kt = 0; kt < kHidden / BK; ++kt) {
        const int stage = kt & 1;
        cp_wait<kRouterStages - 1>();
        __syncthreads();

        if constexpr (BK == 256) {
            // A single x4 activation load serves two adjacent K16 products.
            // Retain the second half of the slab across the refill so the
            // next copies overlap eight dependent MMAs in their original order.
            struct Pair {
                unsigned weights[2][kTiles][4];
                unsigned values[4];
            };

            auto gather = [&](int slot, Pair& p) {
                const int brow = warp * 8 + b_rin;
                const int bcol = slot * 32 + (lane >> 3) * 8;
                auto& v        = p.values;
                ldmatrix_x4(v[0], v[1], v[2], v[3],
                            smem_addr(&Xs[stage][brow * BK + gemm_swz64(brow, bcol)]));
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = slot * 32 + j * 16 + a_coloff;
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) {
                        const int row = n * 16 + a_rowoff;
                        auto& w       = p.weights[j][n];
                        ldmatrix_x4(w[0], w[1], w[2], w[3],
                                    smem_addr(&Ws[stage][row * BK + gemm_swz64(row, col)]));
                    }
                }
            };
            auto accumulate = [&](const Pair& p) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) {
                        const auto& w = p.weights[j][n];
                        mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], w[0], w[1], w[2], w[3],
                                 p.values[2 * j], p.values[2 * j + 1]);
                    }
                }
            };
            constexpr int kHalf = BK / 64;
#pragma unroll
            for (int i = 0; i < kHalf; ++i) {
                Pair p;
                gather(i, p);
                accumulate(p);
            }
            Pair tail[kHalf];
#pragma unroll
            for (int i = 0; i < kHalf; ++i) gather(i + kHalf, tail[i]);
            __syncthreads();
            const int next = kt + kRouterStages;
            if (next < kHidden / BK) { stage_inputs(stage, next); }
            cp_commit();
#pragma unroll
            for (int i = 0; i < kHalf; ++i) accumulate(tail[i]);
        } else {
#pragma unroll
            for (int ki = 0; ki < BK / 16; ++ki) {
                unsigned af[4];
                unsigned bf[2];
                const int acol = ki * 16 + a_coloff;
                const int brow = warp * 8 + b_rin;
                const int bcol = ki * 16 + b_koff;
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(&Xs[stage][brow * BK + gemm_swz64(brow, bcol)]));
#pragma unroll
                for (int n = 0; n < kTiles; ++n) {
                    const int arow = n * 16 + a_rowoff;
                    ldmatrix_x4(af[0], af[1], af[2], af[3],
                                smem_addr(&Ws[stage][arow * BK + gemm_swz64(arow, acol)]));
                    mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3],
                             bf[0], bf[1]);
                }
            }
            __syncthreads();
            const int next = kt + kRouterStages;
            if (next < kHidden / BK) { stage_inputs(stage, next); }
            cp_commit();
        }
    }
    cp_wait<0>();

    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int c   = token0 + warp * 8 + 2 * lid;
#pragma unroll
    for (int n = 0; n < kTiles; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = row0 + n * 16 + gid + (i >> 1) * 8, token = c + (i & 1);
            if (row < kRouterRows && token < tokens)
                scores[static_cast<std::int64_t>(token) * kSparseMoeRouterScoreRows + row] =
                    acc[n][i];
        }
}

// Use one warp for each 16-expert by eight-token tile while
// all tiles fit a single wave and one original token block.
constexpr bool packet_grid(int tokens, int sms) {
    return NINFERNO_BUILD_ARCH >= 80 && tokens <= kRouterNarrow &&
           kRouterBlocks * ((tokens + 7) / 8) <= sms;
}

// Private ring of 16 expert rows and eight tokens. Issue three
// sector-aligned copies a lane. The low two bits rotate each
// eight-value sector within the row for the subsequent LDMATRIX.
__global__ __launch_bounds__(32) void packet_router(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                                    float* y, int tokens) {
    constexpr int Depth = 8;
    constexpr int steps = kHidden / 32;
    const int lane = threadIdx.x, group = lane / 4, p = lane % 4;
    const int row = blockIdx.x * 16, tok = blockIdx.y * 8;
    __shared__ __align__(16) __nv_bfloat16 tile[Depth][24][32];
    const auto copy = [&](int i) {
        const int offset = 32 * i + 8 * p;
        const int sector = 8 * (p ^ (group / 2));
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = min(row + 8 * h + group, kRouterRows - 1);
            cp_async<16, Cache::cg>(&tile[i % Depth][8 * h + group][sector],
                                    w + r * kHidden + offset);
        }
        const int t = min(tok + group, tokens - 1);
        cp_async<16, Cache::cg>(&tile[i % Depth][16 + group][sector], x + t * kHidden + offset);
    };
#pragma unroll
    for (int i = 0; i < Depth - 1; i++) {
        copy(i);
        cp_commit();
    }
    float c[4]  = {};
    const int r = lane % 16, l = lane % 8;
#pragma unroll 8
    for (int i = 0; i < steps; i++) {
        if (i + Depth - 1 < steps) copy(i + Depth - 1);
        cp_commit();
        cp_wait<Depth - 1>();
        __syncwarp();
        auto& current = tile[i % Depth];
        unsigned b[4];
        ldmatrix_x4(b[0], b[1], b[2], b[3],
                    smem_addr(&current[16 + l][8 * ((lane / 8) ^ (l / 2))]));
#pragma unroll
        for (int j = 0; j < 2; j++) {
            unsigned a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3],
                        smem_addr(&current[r][8 * ((j * 2 + lane / 16) ^ (l / 2))]));
            mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[2 * j], b[2 * j + 1]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int e = row + 8 * (i / 2) + group, t = tok + 2 * p + (i & 1);
        if (t < tokens && e < kRouterRows) y[t * kSparseMoeRouterScoreRows + e] = c[i];
    }
}

}
