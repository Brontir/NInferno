#pragma once

#include "ops/moe/moe_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"

namespace ninferno::ops::detail::moe {

struct Iq4XsPacked : generic::GgmlIq4XsDecoder {
    static constexpr bool kF16 = false; // its tables are BF16's, and Turing does not run it
    // All eight nibbles of a word share one mask and one low/high table
    // selector. Group 0 and group 1 each decode two source bytes (4 codes).
    // For four bytes ab cd ef gh, the last permutation returns pairs
    // (b,d) and (f,h) for one MMA, (a,c) and (e,g) for the next.
    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        using namespace generic::ggml_iq;
        const unsigned word = generic::uint4_word(r.qs, j >> 1);
        const unsigned base = word & 0x77777777U;
        const unsigned half = ((word >> 1) & 0x44444444U) | 0x32103210U;
        const auto gather   = [&](unsigned s, unsigned sel) {
            const unsigned l = __byte_perm(__byte_perm(kIq4nlLow0, kIq4nlLow1, s),
                                             __byte_perm(kIq4nlLow2, kIq4nlLow3, s), sel);
            const unsigned h = __byte_perm(__byte_perm(kIq4nlHigh0, kIq4nlHigh1, s),
                                             __byte_perm(kIq4nlHigh2, kIq4nlHigh3, s), sel);
            return __byte_perm(l, h, (j & 1) ? 0x7351U : 0x6240U);
        };
        lo = gather(base, half);
        hi = gather(base >> 16, half >> 16);
    }
};

// Each warp consumes both 128-value halves of a superblock. Keep the two
// loads together so the decoder's shared low/high scale words need only
// be read once. The original two steps still accumulate in the same order.
template <bool Relocated>
__global__ __launch_bounds__(128, 2) void iq4xs_down(GemmArgs a) {
    using D = Iq4XsPacked;
    static_assert(D::kRun == 32);
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = min(8, a.job_count[job]);
    if (count <= 0) return;
    const int col0   = a.job_begin[job];
    const int expert = a.job_expert[job];
    const int group  = (threadIdx.x >> 2) & 7;
    const int quad   = threadIdx.x & 3;
    const int local  = static_cast<int>(blockIdx.x) * 64 + (threadIdx.x >> 5) * 16;
    const int row0   = local + (Relocated ? 0 : expert * a.expert_rows);
    const auto src   = [&] {
        if constexpr (Relocated) return moe_expert_planes<true>(a, expert);
        return a.w;
    }();
    const __nv_bfloat16* cols[1] = {group < count
                                        ? static_cast<const __nv_bfloat16*>(a.x) +
                                              static_cast<std::int64_t>(col0 + group) * a.ldx
                                        : nullptr};
    float acc[1][1][1][4]{};
#pragma unroll 1
    for (int b = 0; b < a.w.groups_per_row; ++b) {
        D::Run first[1][1][2], second[1][1][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row0 + group + 8 * h;
            if constexpr (Relocated) {
                // A custom expert table can rebase the codes on a word
                // boundary. Keep the original decoder's 32-bit loads.
                const int k     = b * 256 + quad * 32;
                first[0][0][h]  = D::load(src, row, k);
                second[0][0][h] = D::load(src, row, k + 128);
            } else {
                // Lanes 0..3 own word positions 0..3 of each code group.
                // Read two adjacent words per lane, with lanes 0,1 supplying
                // positions 0,1 for two groups and lanes 2,3 supplying 2,3.
                // One cross-lane exchange puts each pair back in decoder order.
                const auto blk     = static_cast<std::int64_t>(row) * src.groups_per_row + b;
                const auto* c      = reinterpret_cast<const uint2*>(src.codes + 128 * blk);
                const unsigned dsh = reinterpret_cast<const unsigned*>(src.scales)[blk];
                const unsigned sl  = reinterpret_cast<const unsigned*>(src.high)[blk];
                const bool odd     = (quad & 1) != 0;
                const int ix       = (quad >> 1) + (odd ? 2 : 0);
                uint2 v[4], r[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = c[ix + 4 * i];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned x = __shfl_xor_sync(0xffffffffU, odd ? v[i].x : v[i].y, 1, 4);
                    r[i]             = make_uint2(odd ? x : v[i].x, odd ? v[i].y : x);
                }
                first[0][0][h]  = {make_uint4(r[0].x, r[0].y, r[1].x, r[1].y), sl, dsh};
                second[0][0][h] = {make_uint4(r[2].x, r[2].y, r[3].x, r[3].y), sl >> 16,
                                   (dsh & 0xffffU) | ((dsh >> 8) & 0xff0000U)};
            }
        }
        generic::mma_step<D, 1, 8, 1, 1>(acc, first, cols, 256 * b, quad, a.w.k);
        generic::mma_step<D, 1, 8, 1, 1>(acc, second, cols, 256 * b + 128, quad, a.w.k);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int col = 2 * quad + (e & 1);
        if (col >= count) continue;
        const int row       = group + (e >= 2 ? 8 : 0);
        const auto bias_row = moe_bias_row<Relocated>(a, expert, row0 + row);
        const float y       = acc[0][0][0][e] + moe_bias(a, bias_row);
        static_cast<__nv_bfloat16*>(
            a.out_bf16)[static_cast<std::int64_t>(col0 + col) * a.ldo + local + row] =
            __float2bfloat16_rn(y);
    }
}

inline bool launch_iq4xs_down(Stage stage, int schedule, const GemmArgs& a, dim3 grid,
                              cudaStream_t stream) {
    using Tile = generic::RmmaSchedule<4, 1, 1, 1>;
    if (stage != Stage::Down || a.sub_tiles != 1 || a.row_step != 1 ||
        a.rows % Tile::kRowsPerCta != 0 || a.w.k < 256 || a.w.k > 768 || a.w.k % 256 != 0 ||
        a.w.groups_per_row != a.w.k / 256)
        return false;
    // Register MMA requires a direct GGML plane to start on 16 bytes.
    // The code stride is 128 bytes and the vector offset a multiple of 8.
    if (!a.expert_codes && reinterpret_cast<std::uintptr_t>(a.w.codes) % alignof(uint2)) {
        return false;
    }
    const auto t = schedule_info(schedule);
    if (t.warps_m != Tile::kWarpsM || t.warps_k != Tile::kWarpsK || t.m_tiles != Tile::kMTiles ||
        t.n_tiles != Tile::kNTiles)
        return false;
    // When DRAM limits the old schedule, extra in-flight loads have
    // little to hide. Reuse the existing latency boundary for two
    // simultaneous sets of operands. Missing facts keep the old launch.
    if (!build_features().mma_bf16_native) return false;
    try {
        if (!(generic::dram_bytes_per_sm_cycle() >= generic::kRmmaLatencySwiGluBytes)) {
            return false;
        }
    } catch (const std::exception&) { return false; }
    const auto kernel = a.expert_codes ? iq4xs_down<true> : iq4xs_down<false>;
    CUDA_CHECK(pdl::launch({grid, dim3(Tile::kThreads), 0, stream}, a.pdl != 0, false, kernel, a));
    return true;
}

} // namespace ninferno::ops::detail::moe
