// A16 IQ3_S grouped GateUp, Up and Down projections.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {
namespace {

using Tile = generic::RmmaSchedule<4, 1, 1, 1>;
using Base = generic::GgmlIq3SDecoder;

// All grid magnitudes m are odd in [1,15]. For odd m, (64+m) XOR
// 126 equals 64-m. Thus one XOR can apply four signs before the two
// packed subtractions remove the bias. Both FP16 and BF16 are exact
// for those operands. Keep the 512-word grid and the original scales.
template <int Threads>
struct SignedBlock : Base {
    static_assert(kTableWords % Threads == 0);

    __device__ static __forceinline__ void stage() {
        constexpr int N = kTableWords / Threads;
        unsigned grid[N];
#pragma unroll
        for (int i = 0; i < N; ++i)
            grid[i] = generic::ggml_iq::kIq3sGrid[threadIdx.x + i * Threads];
#pragma unroll
        for (int i = 0; i < N; ++i) table()[threadIdx.x + i * Threads] = grid[i] | 0x40404040U;
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned low   = ((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 255U;
        const unsigned index = low | (((r.qh >> (4 * j)) & 1U) << 8);
        const unsigned nib   = (generic::uint4_word(r.sg, j >> 1) >> (16 * (j & 1))) & 15U;
        const unsigned mask  = ((nib * 0x00204081U) & 0x01010101U) * 126U;
        generic::byte_codes<64, kF16>(table()[index] ^ mask, lo, hi);
    }
};

using SignedIq3S = SignedBlock<Tile::kThreads>;

struct StepIq3S {
    template <int Threads>
    using At = SignedBlock<Threads>;
};

// A five-CTA register budget helps short loops. At four or more
// full blocks it can cost throughput on every iteration.
constexpr bool short_iq3s_down(std::int64_t k) { return k > 0 && k % 256 == 0 && k / 256 < 4; }

static_assert(short_iq3s_down(256) && short_iq3s_down(512) && short_iq3s_down(768));
static_assert(!short_iq3s_down(0) && !short_iq3s_down(384));
static_assert(!short_iq3s_down(1024) && !short_iq3s_down(2048));

// One block of 256 IQ3_S values is two consecutive register MMA steps.
// Issue both before decoding either, preserving their K order. Whole
// rows and one sub-tile remove tail checks and the runtime job divisor.
// Limit registers to allow five four-warp CTAs per SM. Loading both
// halves together otherwise leaves room for as few as three.
template <bool Relocated>
__global__ __launch_bounds__(Tile::kThreads, 5) void iq3s_down(GemmArgs a) {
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
    SignedIq3S::stage();
    __syncthreads();

    float acc[1][1][1][4]{};
    using Runs      = SignedIq3S::Run[1][1][2];
    const auto load = [&](Runs& runs, int k) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (Relocated)
                runs[0][0][h] = SignedIq3S::load(w, row + 8 * h, k + 32 * quad);
            else
                runs[0][0][h] = SignedIq3S::load(a.w, row + 8 * h, k + 32 * quad);
        }
    };
#pragma unroll 1
    for (int k = 0; k < a.w.k; k += 256) {
        Runs first, second;
        load(first, k);
        load(second, k + 128);
        generic::mma_step<SignedIq3S, 1, 8, 1, 1>(acc, first, col, k, quad, a.w.k);
        generic::mma_step<SignedIq3S, 1, 8, 1, 1>(acc, second, col, k + 128, quad, a.w.k);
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

} // namespace

void launch_gemm_ggml_iq3s(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                           cudaStream_t stream) {
    if (build_features().mma_bf16_native &&
        launch_step_tile<StepIq3S, kStepGateUp | kStepUp | kStepDown>(stage, schedule, args, grid,
                                                                      stream)) {
        return;
    }
    if (stage == Stage::Down && args.sub_tiles == 1 && args.row_step == 1 &&
        args.rows % Tile::kRowsPerCta == 0 && short_iq3s_down(args.w.k) &&
        build_features().mma_tensor) {
        const auto tile = schedule_info(schedule);
        if (tile.warps_m == Tile::kWarpsM && tile.warps_k == Tile::kWarpsK &&
            tile.m_tiles == Tile::kMTiles && tile.n_tiles == Tile::kNTiles) {
            const bool relocated = args.expert_codes != nullptr;
            CUDA_CHECK(pdl::launch({grid, dim3(Tile::kThreads), 0, stream}, args.pdl != 0, false,
                                   relocated ? iq3s_down<true> : iq3s_down<false>, args));
            return;
        }
    }
    launch_moe<Base>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
