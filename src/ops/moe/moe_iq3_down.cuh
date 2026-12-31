#pragma once

// IQ3_XXS grouped register MMA GateUp, Up and Down, published and fragment banks.
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

using Iq3DownTile = generic::RmmaSchedule<4, 1, 1, 1>;

template <class Base>
struct Iq3Signs : Base {
    using Run = typename Base::Run;

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned idx = ((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 0xffU;
        generic::byte_codes<0, Base::kF16>(Base::table()[idx], lo, hi);
        const unsigned t     = (generic::uint4_word(r.ss, j >> 1) >> (14 * (j & 1))) & 127U;
        const unsigned signs = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        const unsigned v     = signs >> (4U * (threadIdx.x & 1U));
        // FP16 and BF16 place the sign at bit 15. Shifts 15 and 30 put
        // bits 0 and 1 of v at 15 and 31. Shifts 13 and 28 do the same
        // for bits 2 and 3. v has at most eight bits, so neither product
        // can carry from the lower copy into the upper one.
        lo ^= (v * 0x40008000U) & 0x80008000U;
        hi ^= (v * 0x10002000U) & 0x80008000U;
    }
};

template <class Base>
struct Iq3DownSigns : Iq3Signs<Base> {
    static_assert(Base::kTableWords == 2 * Iq3DownTile::kThreads);

    // Keep the grid's two loads in flight together. Each CTA still
    // stages the original 256 words, with the original barrier.
    __device__ static __forceinline__ void stage() {
        const unsigned tid = threadIdx.x;
        const unsigned a   = generic::ggml_iq::kIq3xxsGrid[tid];
        const unsigned b   = generic::ggml_iq::kIq3xxsGrid[Iq3DownTile::kThreads + tid];
        Base::table()[tid] = a;
        Base::table()[Iq3DownTile::kThreads + tid] = b;
    }
};

// A five-CTA register budget helps short loops. At four or more
// full blocks it can cost throughput on every iteration.
constexpr bool short_iq3xxs_down(std::int64_t k) { return k > 0 && k % 256 == 0 && k / 256 < 4; }

static_assert(short_iq3xxs_down(256) && short_iq3xxs_down(512) && short_iq3xxs_down(768));
static_assert(!short_iq3xxs_down(0) && !short_iq3xxs_down(384));
static_assert(!short_iq3xxs_down(1024) && !short_iq3xxs_down(2048));

// One block of 256 IQ3_XXS values is two consecutive register MMA steps.
// Issue both before decoding either, preserving their K order. Whole
// rows and one sub-tile remove tail checks and the runtime job divisor.
// Limit registers to allow five four-warp CTAs per SM. Loading both
// halves together otherwise leaves room for as few as three.
template <class Base, bool Relocated>
__global__ __launch_bounds__(Iq3DownTile::kThreads, 5) void iq3xxs_down(GemmArgs a) {
    using Decoder = Iq3DownSigns<Base>;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert = a.job_expert[job];
    const int col0   = a.job_begin[job];
    const int group  = (threadIdx.x & 31) >> 2;
    const int quad   = threadIdx.x & 3;
    const int local  = blockIdx.x * Iq3DownTile::kRowsPerCta + (threadIdx.x >> 5) * 16 + group;
    const int row    = local + (Relocated ? 0 : expert * a.expert_rows);
    const auto w     = moe_expert_planes<Relocated>(a, expert);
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
        const int offset  = e >= 2 ? 8 : 0;
        const float value =
            acc[0][0][0][e] + moe_bias(a, moe_bias_row<Relocated>(a, expert, row + offset));
        static_cast<__nv_bfloat16*>(
            a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + local + offset] =
            __float2bfloat16_rn(value);
    }
}

// A wide fragment-order prompt job keeps one 128-value visit live.
// Four column tiles reuse each weight. With eight, the additional
// accumulators and second live visit can consume a warp's register budget.
// Divide the existing list into independent 32-slot spans, including the
// last partial job. No CTA splits the sum of an output across warps.
template <class Base, int Parts>
__global__ __launch_bounds__(128, 3) void iq3xxs_prompt_down(GemmArgs a) {
    static_assert(Parts == 1 || Parts == 2);
    using Decoder    = Iq3DownSigns<Base>;
    constexpr int NT = 4;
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
    const int local = blockIdx.x * Iq3DownTile::kRowsPerCta + (threadIdx.x >> 5) * 16 + group;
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

template <class Base>
bool launch_iq3xxs_prompt_down(const GemmArgs& a, dim3 grid, int tiles, cudaStream_t stream) {
    if ((tiles != 4 && tiles != 8) || a.expert_codes || a.row_step != 1 ||
        a.rows % Iq3DownTile::kRowsPerCta != 0 || !short_iq3xxs_down(a.w.k) ||
        !build_features().mma_bf16_native || (tiles == 8 && grid.y > 65535 / 2))
        return false;
    const bool split = tiles == 8;
    if (split) grid.y *= 2;
    CUDA_CHECK(pdl::launch({grid, dim3(Iq3DownTile::kThreads), 0, stream}, a.pdl != 0, false,
                           split ? iq3xxs_prompt_down<Base, 2> : iq3xxs_prompt_down<Base, 1>, a));
    return true;
}

template <class Base>
void launch_iq3xxs_moe(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                       cudaStream_t stream) {
    using Steps = StepDecoder<Iq3Signs<Base>>;
    if constexpr (kStepPairs) {
        if (launch_step_tile<Steps, kStepGateUp, true>(stage, schedule, args, grid, stream)) return;
    }
    if (launch_step_tile<Steps, kStepGateUp | kStepUp | kStepDown>(stage, schedule, args, grid,
                                                                   stream)) {
        return;
    }
    if (stage == Stage::Down && args.sub_tiles == 1) {
        const auto tile = schedule_info(schedule);
        if constexpr (std::is_same_v<Base, generic::GgmlIq3XxsFragDecoder>) {
            if (tile.warps_m == 4 && tile.warps_k == 1 && tile.m_tiles == 1 &&
                launch_iq3xxs_prompt_down<Base>(args, grid, tile.n_tiles, stream))
                return;
        }
        if (tile.warps_m == Iq3DownTile::kWarpsM && tile.warps_k == Iq3DownTile::kWarpsK &&
            tile.m_tiles == Iq3DownTile::kMTiles && tile.n_tiles == Iq3DownTile::kNTiles) {
            if (args.row_step == 1 && args.rows % Iq3DownTile::kRowsPerCta == 0 &&
                short_iq3xxs_down(args.w.k) && build_features().mma_tensor) {
                CUDA_CHECK(pdl::launch(
                    {grid, dim3(Iq3DownTile::kThreads), 0, stream}, args.pdl != 0, false,
                    args.expert_codes ? iq3xxs_down<Base, true> : iq3xxs_down<Base, false>, args));
                return;
            }
            if (args.expert_codes) {
                launch_moe<Base>(stage, schedule, args, grid, stream);
                return;
            }
            CUDA_CHECK(
                pdl::launch({grid, dim3(Iq3DownTile::kThreads), 0, stream}, args.pdl != 0, false,
                            moe_gemm_kernel<Iq3DownSigns<Base>, Iq3DownTile, Stage::Down>, args));
            return;
        }
    }
    launch_moe<Base>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
