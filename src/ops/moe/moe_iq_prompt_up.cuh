#pragma once

#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

// The gate and up of a prompt for the i-quant banks that take the register MMA even in the fast
// profile: both (Sets 2), or one of two banks in different formats (Sets 1, Stage::Half). Keep the
// planner's jobs, splitting a 64-slot job across two CTAs. A warp holds 32 FP32 accumulators at
// most. Keep three CTAs per SM. A joined bank can opt into both visits to a superblock
// and a valid activation address for every column.
template <class Decoder, int Sets, int Parts, bool Fill>
__global__ __launch_bounds__(128, 3) void iq_prompt_up(GemmArgs a) {
    static_assert((Sets == 1 || Sets == 2) && (Parts == 1 || Parts == 2));
    static_assert(Decoder::kRun == 32);
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = blockIdx.y / Parts, sub = blockIdx.y % Parts;
    if (job >= *a.job_total) return;
    const int count = min(32, a.job_count[job] - 32 * sub);
    if (count <= 0) return;
    const int expert = a.job_expert[job], col0 = a.job_begin[job] + 32 * sub;
    const int lane = threadIdx.x & 31, group = lane >> 2, quad = lane & 3;
    const int local = blockIdx.x * 64 + (threadIdx.x >> 5) * 16 + group;
    const int row0  = expert * a.expert_rows + local * a.row_step;
    const __nv_bfloat16* cols[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = 8 * n + group;
        if constexpr (Fill) {
            // A nonempty job can use its last token for unused columns. MMA never
            // mixes columns, and the store below still tests the true slot count.
            const int token = a.packed_token[col0 + min(c, count - 1)];
            cols[n] =
                static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::int64_t>(token) * a.ldx;
#ifdef __CUDA_ARCH__
            // This is an ordinary activation pointer, never load_act's zero sentinel.
            __builtin_assume(cols[n] != nullptr);
#endif
        } else {
            cols[n] = c < count ? static_cast<const __nv_bfloat16*>(a.x) +
                                      static_cast<std::int64_t>(a.packed_token[col0 + c]) * a.ldx
                                : nullptr;
        }
    }
    Decoder::stage();
    __syncthreads();

    // Each 256-value superblock consists of two complete 128-value
    // visits. Keep every 16-value group in its original FP32 order.
    float acc[Sets][1][4][4]{};
    // With filled columns, unroll both visits to reuse the superblock addresses.
    constexpr int visits = Fill ? 2 : 1;
#pragma unroll visits
    for (int k = 0; k < a.w.k; k += 128) {
        typename Decoder::Run rows[Sets][1][2];
#pragma unroll
        for (int s = 0; s < Sets; ++s) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
                rows[s][0][h] =
                    Decoder::load(a.w, row0 + 8 * h * a.row_step + s * a.up_offset, k + 32 * quad);
        }
        generic::mma_step<Decoder, 4, 8, Sets, 1>(acc, rows, cols, k, quad, a.w.k);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int off  = e >= 2 ? 8 : 0;
        const int row  = row0 + off * a.row_step;
        const float bg = moe_bias(a, row), bu = Sets == 2 ? moe_bias(a, row + a.up_offset) : 0.0F;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * quad + (e & 1);
            if (c >= count) continue;
            auto* cell = static_cast<__nv_bfloat16*>(a.out_bf16) +
                         static_cast<std::int64_t>(col0 + c) * a.ldo + local + off;
            if constexpr (Sets == 2) {
                *cell = __float2bfloat16_rn(
                    moe_activation(a, acc[0][0][n][e] + bg, acc[1][0][n][e] + bu));
            } else {
                // The gate's half is stored in BF16, and the up's multiplies what it stored.
                *cell = moe_half(a, acc[0][0][n][e] + bg, cell);
            }
        }
    }
}

template <class Decoder, class FilledDecoder = void>
bool launch_iq_prompt_up(Stage stage, int schedule, const GemmArgs& a, dim3 grid,
                         cudaStream_t stream) {
    if ((stage != Stage::GateUp && stage != Stage::Half) || a.sub_tiles != 1 ||
        a.expert_codes != nullptr || a.rows <= 0 || a.rows % 64 != 0 || a.w.k <= 0 ||
        a.w.k % 256 != 0 || (a.row_step != 1 && a.row_step != 2) ||
        !build_features().mma_bf16_native)
        return false;
    const auto tile = schedule_info(schedule);
    if (tile.warps_m != 4 || tile.warps_k != 1 || tile.m_tiles != 1 ||
        (tile.n_tiles != 4 && tile.n_tiles != 8))
        return false;
    const bool split = tile.n_tiles == 8;
    if (split) {
        if (grid.y > 65535U / 2) return false;
        grid.y *= 2;
    }
    const auto launch = [&]<int Sets>() {
        constexpr bool fill = Sets == 2 && !std::is_void_v<FilledDecoder>;
        using D             = std::conditional_t<fill, FilledDecoder, Decoder>;
        CUDA_CHECK(pdl::launch(
            {grid, dim3(128), 0, stream}, a.pdl != 0, false,
            split ? iq_prompt_up<D, Sets, 2, fill> : iq_prompt_up<D, Sets, 1, fill>, a));
    };
    if (stage == Stage::GateUp) {
        launch.template operator()<2>();
    } else {
        launch.template operator()<1>();
    }
    return true;
}

} // namespace ninferno::ops::detail::moe
