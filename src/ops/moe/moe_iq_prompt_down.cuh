#pragma once

#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

using IqPromptTile = generic::RmmaSchedule<4, 1, 1, 4>;
static_assert(IqPromptTile::kThreads == 128 && IqPromptTile::kRowsPerCta == 64);

constexpr bool short_iq_prompt_down(std::int64_t k) { return k > 0 && k % 256 == 0 && k / 256 < 4; }

// A wide fragment-order prompt job keeps one 128-value visit live.
// Four column tiles reuse each weight. With eight, the additional
// accumulators and second live visit can consume a warp's register budget.
// Divide the existing list into independent 32-slot spans, including the
// last partial job. No CTA splits the sum of an output across warps.
template <class Decoder, int Parts>
__global__ __launch_bounds__(128, 3) void iq_prompt_down(GemmArgs a) {
    static_assert(Parts == 1 || Parts == 2);
    static_assert(Decoder::kRun == 32);
    constexpr int NT = IqPromptTile::kNTiles;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = blockIdx.y / Parts;
    if (job >= *a.job_total) return;
    const int offset = (blockIdx.y % Parts) * NT * 8;
    const int count  = min(NT * 8, a.job_count[job] - offset);
    if (count <= 0) return;
    const int col0  = a.job_begin[job] + offset;
    const int group = (threadIdx.x & 31) >> 2;
    const int quad  = threadIdx.x & 3;
    const int local = blockIdx.x * IqPromptTile::kRowsPerCta + (threadIdx.x >> 5) * 16 + group;
    const int row   = a.job_expert[job] * a.expert_rows + local;
    const __nv_bfloat16* cols[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int c = n * 8 + group;
        cols[n]     = c < count ? static_cast<const __nv_bfloat16*>(a.x) +
                                  static_cast<std::int64_t>(col0 + c) * a.ldx
                                : nullptr;
    }
    Decoder::stage();
    __syncthreads();
    float acc[1][1][NT][4]{};
#pragma unroll 1
    for (int k = 0; k < a.w.k; k += 128) {
        typename Decoder::Run rows[1][1][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rows[0][0][h] = Decoder::load(a.w, row + h * 8, k + quad * 32);
        }
        generic::mma_step<Decoder, NT, 8, 1, 1>(acc, rows, cols, k, quad, a.w.k);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int h      = (e >> 1) * 8;
        const float bias = moe_bias(a, row + h);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int c = n * 8 + 2 * quad + (e & 1);
            if (c >= count) continue;
            const auto idx = static_cast<std::int64_t>(col0 + c) * a.ldo + local + h;
            static_cast<__nv_bfloat16*>(a.out_bf16)[idx] =
                __float2bfloat16_rn(acc[0][0][n][e] + bias);
        }
    }
}

template <class Decoder>
bool launch_iq_prompt_down(const GemmArgs& a, dim3 grid, int tiles, cudaStream_t stream) {
    if ((tiles != 4 && tiles != 8) || a.expert_codes || a.row_step != 1 || a.rows <= 0 ||
        a.rows % IqPromptTile::kRowsPerCta != 0 || !short_iq_prompt_down(a.w.k) ||
        !build_features().mma_bf16_native || (tiles == 8 && grid.y > 65535 / 2))
        return false;
    const bool split = tiles == 8;
    if (split) grid.y *= 2;
    CUDA_CHECK(pdl::launch({grid, dim3(IqPromptTile::kThreads), 0, stream}, a.pdl != 0, false,
                           split ? iq_prompt_down<Decoder, 2> : iq_prompt_down<Decoder, 1>, a));
    return true;
}

} // namespace ninferno::ops::detail::moe
