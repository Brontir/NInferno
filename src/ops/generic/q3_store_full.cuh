#pragma once

// A complete row tile of the ordinary Q3_K register MMA. SM75 spends much of
// the time on a long streamed projection issuing separate 16-byte sectors
// and rereading the 12-byte scale header. Keep the existing K partition and
// arithmetic. There is no additional activation buffer or conversion launch.
#include "ops/generic/generic_gemm.cuh"

namespace ninferno::ops::detail::generic {

using Q3StoreSchedule = RmmaSchedule<1, 4, 2, 1, 1>;

struct GgmlQ3KFullDecoder : GgmlQ3KDecoder {
    static constexpr bool kStageActs = false;

    // Four consecutive lanes collectively read one aligned 32-byte sector.
    // Individually they need words (0,4), (1,5), (2,6) and (3,7). Read
    // adjacent pairs in order 0,2,1,3. Then each neighbor exchanges one word.
    __device__ __forceinline__ static uint2 fetch_pair(const unsigned* p, int lane) {
        const int j = ((lane & 1) << 1) | (lane >> 1);
        return *reinterpret_cast<const uint2*>(p + 2 * j);
    }

    __device__ __forceinline__ static uint2 restitch(uint2 p) {
        const bool odd      = threadIdx.x & 1;
        const unsigned take = __shfl_xor_sync(0xffffffffU, odd ? p.x : p.y, 1);
        return odd ? make_uint2(take, p.y) : make_uint2(p.x, take);
    }

    // A row quad holds three distinct words. The fourth lane rereads the
    // third instead of stepping into the following block, which may not exist.
    __device__ __forceinline__ static void finish_row(Run& r, int k0) {
        const unsigned sc = r.sc.x;
        r.sc.x            = __shfl_sync(0xffffffffU, sc, 0, 4);
        r.sc.y            = __shfl_sync(0xffffffffU, sc, 1, 4);
        r.s2              = __shfl_sync(0xffffffffU, sc, 2, 4);
        r.qs              = restitch(r.qs);
        r.hm              = restitch(r.hm);
        GgmlQ3KDecoder::unpack(r, k0);
    }
};

#if NINFERNO_BUILD_ARCH == 75
// NINFERNO-SPECIAL(arch:sm75): the ordinary Store schedule on a full tile.
// One member per old four-way reduction. The unmodified generic path is
// used for every other schedule, partial tile, or unaligned weight plane.
template <>
__global__
__launch_bounds__(128, 3) void rmma_kernel<GgmlQ3KFullDecoder, Q3StoreSchedule, Epilogue::Store,
                                           false, RmmaSums::OnesMma>(GemmArgs a) {
    constexpr int WK = Q3StoreSchedule::kWarpsK;
    constexpr int MT = Q3StoreSchedule::kMTiles;
    using D          = GgmlQ3KFullDecoder;
    using Run        = typename D::Run;

    struct Packet {
        Run weights[2 * MT];
        unsigned acts[16];
    };

    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int qd = lane & 3, group = lane >> 2;
    // Two independent m16 results use the same converted input operands.
    const int out = int(blockIdx.x) * (16 * MT) + group;
    const int row = a.row_begin + out;
    // The step stride is even. Each warp always sees the same half of
    // a 256-value block and advances by WK/2 whole blocks.
    const int half   = w & 1;
    const int groups = a.groups_per_row;
    // MMA columns are independent. Inactive ones read the last live token
    // and are discarded before any store, including on segmented output.
    const int token = min(group, a.tokens - 1);
    const auto* x =
        static_cast<const __nv_bfloat16*>(a.x) + std::int64_t(token) * a.ldx + 4 * qd + w * 128;
    const int steps        = a.k / (128 * WK);
    float acc[1][MT][1][4] = {};
    auto fetch             = [&](Packet& p, int i) {
#    pragma unroll
        for (int j = 0; j < 2 * MT; ++j) {
            std::int64_t blk = std::int64_t(row + 8 * j) * groups + (w >> 1) + i * (WK / 2);
            const auto* cb   = reinterpret_cast<const unsigned*>(a.codes + blk * 96);
            const auto* sc   = reinterpret_cast<const unsigned*>(a.high + blk * 12);
            auto& r          = p.weights[j];
            r.qs             = D::fetch_pair(cb + 8 + 8 * half, qd);
            r.hm             = D::fetch_pair(cb, qd);
            r.sc.x           = sc[min(2, qd)];
            r.sc.y           = 0;
            r.s2             = 0;
            r.d              = reinterpret_cast<const unsigned short*>(a.scales)[blk];
        }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint2 v           = load_vec<uint2>(x + 128 * WK * i + 16 * j);
            p.acts[2 * j]     = v.x;
            p.acts[2 * j + 1] = v.y;
        }
    };
    auto compute = [&](Packet p) {
        Run weights[1][MT][2];
#    pragma unroll
        for (int j = 0; j < 2 * MT; ++j) {
            D::finish_row(p.weights[j], half * 128);
            weights[0][j / 2][j % 2] = p.weights[j];
        }
        const __nv_bfloat16* cols[1] = {nullptr};
        mma_step<D, 1, 8, 1, MT, false, true, 0>(acc, weights, cols, 0, qd, a.k, nullptr, p.acts,
                                                 false, nullptr, nullptr);
    };

    Packet head;
    fetch(head, 0);
#    pragma unroll 1
    for (int i = 1; i < steps; ++i) {
        Packet next;
        fetch(next, i);
        compute(head);
        head = next;
    }
    compute(head);

    // Keep the sequential 0 + 1 + 2 + 3 warp sum of rmma_kernel.
    __shared__ float partial[WK - 1][MT][4][32];
    static_assert(sizeof(partial) == geometry::rmma_partial_bytes(1, WK, 1, MT, 1));
    if (w != 0) {
#    pragma unroll
        for (int m = 0; m < MT; ++m)
#    pragma unroll
            for (int i = 0; i < 4; ++i) partial[w - 1][m][i][lane] = acc[0][m][0][i];
    }
    __syncthreads();
    if (w != 0) return;
#    pragma unroll
    for (int m = 0; m < MT; ++m)
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = acc[0][m][0][i];
#    pragma unroll
            for (int j = 0; j < WK - 1; ++j) v += partial[j][m][i][lane];
            int col = 2 * qd + (i & 1);
            if (col < a.tokens)
                store_output<Epilogue::Store>(a, out + 16 * m + (i < 2 ? 0 : 8), col, v);
        }
}
#endif

} // namespace ninferno::ops::detail::generic
