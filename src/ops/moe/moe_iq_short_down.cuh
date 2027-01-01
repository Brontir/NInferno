#pragma once

// A short grouped Down job. Two consecutive 128-value steps read a whole
// codebook block. Both loads precede either decode. The two MMA calls
// still accumulate in increasing K order. The launcher guarantees one
// 8-slot subtile and whole 64-row CTAs with one warp per output tile.
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

template <class Decoder, bool Relocated>
__device__ __forceinline__ void iq_short_down(const GemmArgs& a) {
    using Tile = generic::RmmaSchedule<4, 1, 1, 1>;
    static_assert(Decoder::kRun == 32);
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert            = a.job_expert[job];
    const int col0              = a.job_begin[job];
    const int group             = (threadIdx.x & 31) >> 2;
    const int quad              = threadIdx.x & 3;
    const int local             = blockIdx.x * Tile::kRowsPerCta + (threadIdx.x >> 5) * 16 + group;
    const int row               = local + (Relocated ? 0 : expert * a.expert_rows);
    const auto w                = moe_expert_planes<Relocated>(a, expert);
    const __nv_bfloat16* col[1] = {group < count
                                       ? static_cast<const __nv_bfloat16*>(a.x) +
                                             static_cast<std::int64_t>(col0 + group) * a.ldx
                                       : nullptr};
    Decoder::stage();
    __syncthreads();

    float acc[1][1][1][4]{};
    using Runs      = typename Decoder::Run[1][1][2];
    const auto load = [&](Runs& runs, int k) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (Relocated)
                runs[0][0][h] = Decoder::load(w, row + 8 * h, k + 32 * quad);
            else
                runs[0][0][h] = Decoder::load(a.w, row + 8 * h, k + 32 * quad);
        }
    };
#pragma unroll 1
    for (int k = 0; k < a.w.k; k += 256) {
        Runs first, second;
        load(first, k);
        load(second, k + 128);
        generic::mma_step<Decoder, 1, 8, 1, 1>(acc, first, col, k, quad, a.w.k);
        generic::mma_step<Decoder, 1, 8, 1, 1>(acc, second, col, k + 128, quad, a.w.k);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int c = 2 * quad + (e & 1);
        if (c >= count) continue;
        const int offset = e >= 2 ? 8 : 0;
        const float value =
            acc[0][0][0][e] + moe_bias(a, moe_bias_row<Relocated>(a, expert, row + offset));
        static_cast<__nv_bfloat16*>(
            a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + local + offset] =
            __float2bfloat16_rn(value);
    }
}

} // namespace ninferno::ops::detail::moe
