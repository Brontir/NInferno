#pragma once

#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

using IqPromptTile = generic::RmmaSchedule<4, 1, 1, 4>;
static_assert(IqPromptTile::kThreads == 128 && IqPromptTile::kRowsPerCta == 64);

constexpr bool short_iq_prompt_down(std::int64_t k) { return k > 0 && k % 256 == 0 && k / 256 < 4; }

// A 32-slot span keeps a single 128-value visit live. Divide a
// 64-slot job across two independent CTAs, keeping the K order of
// each output. With two row tiles the warp shares the columns of
// its activation between them. A half-filled span needs only two
// groups of eight. Each occupied slot still has one writer.
template <class Decoder, int Parts, int MT = 1>
__global__ __launch_bounds__(128, (MT == 1 ? 3 : 2)) void iq_prompt_down(GemmArgs a) {
    static_assert(Parts == 1 || Parts == 2);
    static_assert(MT == 1 || MT == 2);
    static_assert(Decoder::kRun == 32);
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = blockIdx.y / Parts;
    if (job >= *a.job_total) return;
    const int offset = (blockIdx.y % Parts) * 32;
    const int count  = min(32, a.job_count[job] - offset);
    if (count <= 0) return;
    const int col0  = a.job_begin[job] + offset;
    const int group = (threadIdx.x & 31) >> 2;
    const int quad  = threadIdx.x & 3;
    const int local =
        blockIdx.x * IqPromptTile::kRowsPerCta * MT + (threadIdx.x >> 5) * 16 * MT + group;
    const int row = a.job_expert[job] * a.expert_rows + local;
    Decoder::stage();
    __syncthreads();
    const auto span = [&](auto tiles) {
        constexpr int NT = decltype(tiles)::value;
        const __nv_bfloat16* cols[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int c = n * 8 + group;
            if constexpr (MT == 2) {
                // As in GateUp, a dummy column reads the last valid one.
                // No MMA mixes columns and the stores use the true count.
                cols[n] = static_cast<const __nv_bfloat16*>(a.x) +
                          static_cast<std::int64_t>(col0 + min(c, count - 1)) * a.ldx;
#ifdef __CUDA_ARCH__
                __builtin_assume(cols[n] != nullptr);
#endif
            } else {
                cols[n] = c < count ? static_cast<const __nv_bfloat16*>(a.x) +
                                          static_cast<std::int64_t>(col0 + c) * a.ldx
                                    : nullptr;
            }
        }
        float acc[1][MT][NT][4]{};
#pragma unroll 1
        for (int k = 0; k < a.w.k; k += 128) {
            typename Decoder::Run rows[1][MT][2];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    rows[0][m][h] = Decoder::load(a.w, row + 16 * m + h * 8, k + quad * 32);
                }
            }
            generic::mma_step<Decoder, NT, 8, 1, MT>(acc, rows, cols, k, quad, a.w.k);
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h      = 16 * m + (e >> 1) * 8;
                const float bias = moe_bias(a, row + h);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int c = n * 8 + 2 * quad + (e & 1);
                    if (c >= count) continue;
                    const auto idx = static_cast<std::int64_t>(col0 + c) * a.ldo + local + h;
                    static_cast<__nv_bfloat16*>(a.out_bf16)[idx] =
                        __float2bfloat16_rn(acc[0][m][n][e] + bias);
                }
            }
        }
    };
    if constexpr (MT == 2) {
        if (count <= 16) return span(std::integral_constant<int, 2>{});
    }
    span(std::integral_constant<int, 4>{});
}

template <class Decoder, class WideDecoder = Decoder>
bool launch_iq_prompt_down(const GemmArgs& a, dim3 grid, int tiles, cudaStream_t stream) {
    if ((tiles != 4 && tiles != 8) || a.expert_codes || a.row_step != 1 || a.rows <= 0 ||
        a.rows % IqPromptTile::kRowsPerCta != 0 || !short_iq_prompt_down(a.w.k) ||
        !build_features().mma_bf16_native || (tiles == 8 && grid.y > 65535 / 2))
        return false;
    const bool split = tiles == 8;
    if (split) grid.y *= 2;
    if (a.rows % (2 * IqPromptTile::kRowsPerCta) == 0) {
        grid.x /= 2;
        CUDA_CHECK(pdl::launch(
            {grid, dim3(IqPromptTile::kThreads), 0, stream}, a.pdl != 0, false,
            split ? iq_prompt_down<WideDecoder, 2, 2> : iq_prompt_down<WideDecoder, 1, 2>, a));
        return true;
    }
    CUDA_CHECK(pdl::launch({grid, dim3(IqPromptTile::kThreads), 0, stream}, a.pdl != 0, false,
                           split ? iq_prompt_down<Decoder, 2> : iq_prompt_down<Decoder, 1>, a));
    return true;
}

} // namespace ninferno::ops::detail::moe
